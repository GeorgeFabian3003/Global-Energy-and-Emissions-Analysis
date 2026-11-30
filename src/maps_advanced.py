"""Advanced interactive map layers (Plotly + ISO 3 codes, exported as HTML for GitHub Pages).

Layers made here (in addition to the indicator maps in maps.py):
  * country clusters           machine-learning segmentation of electricity mixes
  * dominant electricity source animated by year (2000-2024)
  * change since 2015          renewable share, fossil share, solar+wind share, emissions intensity
  * coal peak year             when each country's coal generation peaked (2000-2024)
  * net import dependence      animated by year (made by maps.py when the enriched table is passed)
  * country comparison page    pick several countries and an indicator, compare the 2000-2024 lines

Rules (same as the rest of the project): countries only, joined on ISO 3 codes; 2025 not shown;
missing data stays grey (never zero); colours are fixed across years.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from . import maps as M

PALETTE = ["#4e79a7", "#f28e2b", "#59a14f", "#e15759", "#76b7b2", "#b07aa1", "#edc948", "#9c755f",
           "#bab0ac", "#ff9da7"]
SOURCE_COLOURS = {"Solar": "#f2c14e", "Wind": "#4aa3a2", "Hydro": "#2a6fb0", "Bioenergy": "#7fb069",
                  "Other renewables": "#b5d99c", "Nuclear": "#8e6bbf", "Coal": "#3d3d3d", "Gas": "#d9822b",
                  "Other fossil": "#a0522d"}


def _rows(df: pd.DataFrame, fn) -> pd.Series:
    """Hover text built row by row with plain Python strings (independent of the pandas string backend)."""
    return pd.Series([fn(r) for r in df.itertuples()], index=df.index, dtype=object)


def _legend_map(traces, title: str, note: str, height: int = 620, animated: bool = False):
    """Map with one legend entry per category. Animated maps get extra bottom room for the year slider."""
    import plotly.graph_objects as go
    fig = go.Figure(traces)
    fig.update_layout(title=dict(text=title, x=0.02), geo=M.GEO, height=height + (30 if animated else 0),
                      margin=dict(l=10, r=10, t=60, b=150 if animated else 70),
                      legend=dict(orientation="v", x=1.0, xanchor="right", y=0.5, font=dict(size=12), bgcolor="rgba(255,255,255,0.7)"),
                      annotations=[dict(text=note, xref="paper", yref="paper", x=0, y=-0.30 if animated else -0.12, showarrow=False,
                                        font=dict(size=10, color="#555"), xanchor="left")])
    return fig


def _category_trace(sub: pd.DataFrame, name: str, colour: str, hover: pd.Series):
    import plotly.graph_objects as go
    return go.Choropleth(locations=sub["iso_3_code"], locationmode="ISO-3", z=[1] * len(sub), text=hover,
                         hoverinfo="text", colorscale=[[0, colour], [1, colour]], showscale=False, name=name,
                         showlegend=True, legendgroup=name, marker=dict(line=dict(color="#7a7a7a", width=0.3)))


# --------------------------------------------------------------------------- clusters
def make_cluster_map(clusters: pd.DataFrame, centroids: pd.DataFrame):
    names = centroids.sort_values("cluster")["cluster_name"].tolist()
    traces = []
    for i, nm in enumerate(names):
        s = clusters[clusters["cluster_name"] == nm]
        c = centroids[centroids["cluster_name"] == nm].iloc[0]
        profile = (f"solar+wind {c['solar_wind_share']:.0f}%, hydro {c['hydro_share']:.0f}%, nuclear {c['nuclear_share']:.0f}%, "
                   f"coal {c['coal_share']:.0f}%, gas {c['gas_share']:.0f}%")
        hover = _rows(s, lambda r: f"<b>{r.area}</b> ({r.iso_3_code})<br>Cluster: {nm}<br>Cluster profile: {profile}")
        traces.append(_category_trace(s, f"{nm} ({len(s)})", PALETTE[i % len(PALETTE)], hover))
    return _legend_map(traces, "Country clusters by electricity mix, 2024 (K-means on mix shares and emissions intensity)",
                       f"{M.SOURCE_NOTE} Only countries with at least {C.MIN_TWH_FOR_SHARE_RANKING:g} TWh are clustered; "
                       "grey = not clustered. Clusters are descriptive groupings, not rankings.")


# --------------------------------------------------------------------------- dominant source by year
def make_dominant_source_map(cy: pd.DataFrame):
    import plotly.graph_objects as go
    d = M.prepare_map_data(cy)
    d = d.dropna(subset=["dominant_source"])
    ys = sorted(d["year"].unique())
    cats = [c for c in SOURCE_COLOURS if c in set(d["dominant_source"])]

    def traces(y):
        s = d[d["year"] == y]
        out = []
        for c in cats:
            t = s[s["dominant_source"] == c]
            hover = _rows(t, lambda r: f"<b>{r.area}</b> ({r.iso_3_code}, {y})<br>Dominant source: {c}"
                          f"<br>Share of generation: {r.dominant_share:.1f}%<br>Total generation: {r.total_generation:,.1f} TWh")
            out.append(_category_trace(t, c, SOURCE_COLOURS[c], hover))
        return out

    frames = [go.Frame(data=traces(y), name=str(y), layout=go.Layout(title_text=f"Dominant electricity source, {y}"))
              for y in ys]
    steps = [dict(method="animate", label=str(y), args=[[str(y)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                      transition=dict(duration=0))]) for y in ys]
    fig = _legend_map(traces(ys[-1]), f"Dominant electricity source, {ys[-1]}",
                      f"{M.SOURCE_NOTE} Dominant = largest of the nine individual sources (totals are not compared).",
                      height=620, animated=True)
    fig.frames = frames
    fig.update_layout(
        sliders=[dict(active=len(ys) - 1, steps=steps, x=0.12, len=0.85, y=0.0, currentvalue=dict(prefix="Year: "))],
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=0.0, direction="left", buttons=[
            dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=700, redraw=True), fromcurrent=True,
                                                                  transition=dict(duration=0))]),
            dict(label="Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])])
    return fig


# --------------------------------------------------------------------------- change since 2015
CHANGE_LAYERS = {
    "renewable_share": dict(label="renewable share", unit="percentage points", short="pp", scale="RdBu", cap=40),
    "fossil_share": dict(label="fossil share", unit="percentage points", short="pp", scale="RdBu_r", cap=40),
    "wind_and_solar_share": dict(label="solar and wind share", unit="percentage points", short="pp", scale="RdBu", cap=30),
    "emissions_intensity_gco2e_kwh": dict(label="emissions intensity", unit="gCO2e/kWh", short="g", scale="RdBu_r", cap=400),
}


def change_table_generic(cy: pd.DataFrame, key: str, start: int = C.GROWTH_START, end: int = C.LAST_COMPLETE_YEAR,
                         min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """Absolute change in `key` between two years for countries with >= min_twh in both years."""
    a = cy[cy["year"] == start].set_index("iso_3_code")
    b = cy[cy["year"] == end].set_index("iso_3_code")
    t = b[["area", "continent", key, "total_generation"]].join(a[[key, "total_generation"]], rsuffix="_start", how="inner")
    t = t[(t["total_generation"] >= min_twh) & (t["total_generation_start"] >= min_twh)].dropna(subset=[key, f"{key}_start"])
    t["change"] = t[key] - t[f"{key}_start"]
    return t.reset_index()


def make_change_layer(cy: pd.DataFrame, key: str, start: int = C.GROWTH_START, end: int = C.LAST_COMPLETE_YEAR):
    import plotly.graph_objects as go
    cfg = CHANGE_LAYERS[key]
    t = change_table_generic(cy, key, start, end)
    lim = float(min(cfg["cap"], t["change"].abs().quantile(0.98)))
    nd = 1 if cfg["short"] == "pp" else 0
    L = cfg["label"].capitalize()
    hover = _rows(t, lambda r: f"<b>{r.area}</b> ({r.iso_3_code})<br>{L} {start}: {getattr(r, key + '_start'):,.{nd}f}"
                  f"<br>{L} {end}: {getattr(r, key):,.{nd}f}<br>Change: {r.change:+,.{nd}f} {cfg['short']}")
    fig = go.Figure(go.Choropleth(locations=t["iso_3_code"], locationmode="ISO-3", z=t["change"].clip(-lim, lim), text=hover,
                                  hoverinfo="text", colorscale=cfg["scale"], zmid=0, zmin=-lim, zmax=lim,
                                  marker=dict(line=dict(color="#7a7a7a", width=0.3)),
                                  colorbar=dict(title=cfg["short"], thickness=14, len=0.7)))
    fig.update_layout(title=dict(text=f"Change in {cfg['label']}, {start} to {end} ({cfg['unit']})", x=0.02), geo=M.GEO,
                      height=600, margin=dict(l=10, r=10, t=60, b=60),
                      annotations=[dict(text=f"{M.SOURCE_NOTE} Countries with at least {C.MIN_TWH_FOR_SHARE_RANKING:g} TWh in both "
                                             f"years; colours capped at +/-{lim:.0f}.", xref="paper", yref="paper", x=0, y=-0.1,
                                        showarrow=False, font=dict(size=10, color="#555"), xanchor="left")])
    return fig


# --------------------------------------------------------------------------- coal peak year
def make_coal_peak_map(coal: pd.DataFrame):
    import plotly.graph_objects as go
    t = coal.copy()
    hover = _rows(t, lambda r: f"<b>{r.area}</b> ({r.iso_3_code})<br>Coal peak year (2000-2024): {r.coal_peak_year}"
                  f"<br>Peak coal generation: {r.coal_peak_twh:,.1f} TWh<br>2024 coal generation: {r.coal_latest_twh:,.1f} TWh"
                  f"<br>Change since peak: {r.fall_from_peak_pct:.0f}%<br>Status: {r.status}"
                  + (" (peak at the edge of the window)" if r.edge_case else ""))
    fig = go.Figure(go.Choropleth(locations=t["iso_3_code"], locationmode="ISO-3", z=t["coal_peak_year"], text=hover,
                                  hoverinfo="text", colorscale="Plasma_r", zmin=2000, zmax=2024,
                                  marker=dict(line=dict(color="#7a7a7a", width=0.3)),
                                  colorbar=dict(title="Peak year", thickness=14, len=0.7)))
    fig.update_layout(title=dict(text="Year of peak coal generation, 2000-2024", x=0.02), geo=M.GEO, height=600,
                      margin=dict(l=10, r=10, t=60, b=60),
                      annotations=[dict(text=f"{M.SOURCE_NOTE} Countries with at least 1 TWh of coal at their peak and data in every year 2000-2024. "
                                             "A peak in 2000 or 2024 may lie outside the window. Grey = little or no coal, or incomplete data.",
                                        xref="paper", yref="paper", x=0, y=-0.1, showarrow=False, font=dict(size=10, color="#555"),
                                        xanchor="left")])
    return fig


# --------------------------------------------------------------------------- country comparison page
COMPARE_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Country comparison</title>
<script src="https://cdn.plot.ly/plotly-__PLOTLY_VERSION__.min.js"></script>
<style>
 body{font-family:Arial,Helvetica,sans-serif;margin:0;padding:12px 16px;color:#222}
 h1{font-size:20px;margin:0 0 8px}
 .wrap{display:flex;flex-wrap:wrap;gap:16px}
 .side{width:260px}
 select{font-size:14px;padding:4px}
 #countries{width:100%;height:420px}
 #chart{flex:1;min-width:420px;height:520px}
 .note{font-size:12px;color:#555;margin-top:6px}
</style></head><body>
<h1>Compare countries over time (2000-2024)</h1>
<div class="wrap">
 <div class="side">
  <label>Indicator<br><select id="ind"></select></label><br><br>
  <label>Countries (hold Ctrl / Cmd to select several)<br><select id="countries" multiple></select></label>
 </div>
 <div id="chart"></div>
</div>
<div class="note">__NOTE__</div>
<script>
const D = __DATA__;
const el = id => document.getElementById(id);
const sel = el('ind'), cs = el('countries');
Object.keys(D.cfg).forEach(k => { const o = document.createElement('option'); o.value = k; o.textContent = D.cfg[k].label + ' (' + D.cfg[k].unit + ')'; sel.appendChild(o); });
sel.value = 'renewable_share' in D.cfg ? 'renewable_share' : Object.keys(D.cfg)[0];
const last = D.years.length - 1;
const order = D.iso.map((iso, i) => i).sort((a, b) => D.names[a].localeCompare(D.names[b]));
const big = D.iso.map((iso, i) => i).sort((a, b) => (D.data.total_generation[last][b] || 0) - (D.data.total_generation[last][a] || 0)).slice(0, 5);
order.forEach(i => { const o = document.createElement('option'); o.value = i; o.textContent = D.names[i] + ' (' + D.iso[i] + ')'; o.selected = big.includes(i); cs.appendChild(o); });
function draw() {
  const key = sel.value, c = D.cfg[key];
  const picked = Array.from(cs.selectedOptions).map(o => +o.value);
  const traces = picked.map(i => ({x: D.years, y: D.years.map((y, yi) => D.data[key][yi][i]), mode: 'lines+markers', name: D.names[i],
    connectgaps: false, hovertemplate: D.names[i] + ' %{x}: %{y:,.1f} ' + c.unit + '<extra></extra>'}));
  Plotly.react('chart', traces, {title: {text: c.label + ' (' + c.unit + ')', x: 0.02}, margin: {l: 60, r: 10, t: 50, b: 40},
    yaxis: {title: c.unit, type: c.log ? 'log' : 'linear'}, xaxis: {title: 'Year'}, legend: {orientation: 'h', y: -0.15}}, {responsive: true, displaylogo: false});
}
sel.onchange = draw; cs.onchange = draw; draw();
</script></body></html>
"""


def make_country_comparison(cy: pd.DataFrame, name: str = "country_comparison") -> Path:
    payload = M.explorer_payload(cy)
    html = (COMPARE_TEMPLATE.replace("__PLOTLY_VERSION__", M._plotlyjs_version(None))
            .replace("__NOTE__", M.SOURCE_NOTE + " Gaps in a line mean missing data (never zero). Generation and emissions can use a log axis.")
            .replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    M.MAP_DIR.mkdir(parents=True, exist_ok=True)
    path = M.MAP_DIR / f"{name}.html"
    path.write_text(html, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- one call
def make_advanced_maps(cye: pd.DataFrame, adv: dict):
    """Build every advanced layer. `cye` is the enriched country-year table, `adv` the run_advanced() dict.
    Returns (paths, {file name: description})."""
    paths, links = [], {}

    def add(fig, name, text):
        p = M._save(fig, name)
        paths.append(p)
        links[p.name] = text

    if "clusters" in adv and len(adv["clusters"]):
        add(make_cluster_map(adv["clusters"], adv["cluster_centroids"]), "map_country_clusters_2024",
            "Country clusters by electricity mix, 2024 (machine learning)")
    if "dominant_source" in cye.columns:
        add(make_dominant_source_map(cye), "map_dominant_source_by_year", "Dominant electricity source, animated by year, 2000-2024")
    for key in CHANGE_LAYERS:
        if key == "renewable_share" or key not in cye.columns:
            continue            # the renewable-share change map already exists in maps.py
        add(make_change_layer(cye, key), f"map_{key}_change_2015_2024", f"Change since 2015: {CHANGE_LAYERS[key]['label']}")
    if "coal_peak" in adv and len(adv["coal_peak"]):
        add(make_coal_peak_map(adv["coal_peak"]), "map_coal_peak_year", "Year of peak coal generation, 2000-2024")
    p = make_country_comparison(cye)
    paths.append(p)
    links[p.name] = "Country comparison: pick countries and an indicator (lines, 2000-2024)"
    return paths, links
