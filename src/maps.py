"""Phase 10b: interactive world maps (Python + Plotly + ISO 3 country codes), saved as HTML.

Maps made here
--------------
1. One animated map per indicator, with a year slider and play button (2000-2024):
   total generation, renewable share, fossil share, clean share, solar+wind generation,
   solar+wind share, emissions, emissions intensity.
2. An EXPLORER page: one map with an indicator drop-down, a year slider and a play button.
   Pure Plotly.js (data embedded in the page), so it works from a GitHub Pages link or a local file.
3. A change map: renewable share, 2015 -> 2024, in percentage points.
4. An Energy Transition Performance Index (ETPI) map.
5. index.html: a landing page that links to all of the above.

Rules followed (same as the rest of the project)
-------------------------------------------------
* Countries only, matched on the ISO 3 code (never on the name). Region/group rows are never mapped.
* 2025 is provisional (95 countries): left out of the maps by default.
* Missing values stay missing (grey on the map). They are never shown as zero.
* Colour scales are fixed across years so that colours mean the same thing in 2000 and in 2024.
* Strongly skewed indicators (generation, emissions) use a log colour scale; hover text shows real values.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

MAP_DIR = C.ROOT / "docs" / "maps"       # inside docs/ so GitHub Pages (folder: /docs) can serve it
MAP_START_YEAR = 2000          # before 2000 many countries are missing: maps would mislead
SOURCE_NOTE = ("Source: Ember global yearly electricity data (release_generation_yearly_global.csv). "
               "Countries only. Grey = no data. 2025 is provisional and not shown.")

# key: (label, unit, colour scale, scale type, fixed range or None)
INDICATORS: dict[str, dict] = {
    "total_generation": dict(label="Total electricity generation", unit="TWh", scale="Viridis", log=True),
    "renewable_share": dict(label="Renewable share of generation", unit="%", scale="YlGn", log=False, rng=(0, 100)),
    "fossil_share": dict(label="Fossil fuel share of generation", unit="%", scale="OrRd", log=False, rng=(0, 100)),
    "clean_share": dict(label="Clean share (renewables + nuclear)", unit="%", scale="Tealgrn", log=False, rng=(0, 100)),
    "wind_and_solar": dict(label="Solar and wind generation", unit="TWh", scale="Sunsetdark", log=True),
    "wind_and_solar_share": dict(label="Solar and wind share of generation", unit="%", scale="YlOrBr", log=False, q=0.98),
    "emissions_total_mtco2e": dict(label="Electricity emissions", unit="MtCO2e", scale="Inferno_r", log=True),
    "emissions_intensity_gco2e_kwh": dict(label="Emissions intensity", unit="gCO2e/kWh", scale="RdYlGn_r", log=False, q=0.98),
    # extra indicators: only used when the (enriched) country-year table has the column
    "coal_share": dict(label="Coal share of generation", unit="%", scale="Greys", log=False, rng=(0, 100)),
    "net_import_dependence": dict(label="Net import dependence (negative = net exporter)", unit="% of demand",
                                  scale="RdBu_r", log=False, rng=(-100, 100), signed=True),
    "effective_sources": dict(label="Effective number of sources (diversification)", unit="sources", scale="Viridis",
                              log=False, rng=(1, 6)),
}
CORE_INDICATORS = ["total_generation", "renewable_share", "fossil_share", "clean_share", "wind_and_solar",
                   "wind_and_solar_share", "emissions_total_mtco2e", "emissions_intensity_gco2e_kwh"]


def available_indicators(cy: pd.DataFrame) -> list[str]:
    """Indicators whose column exists in the table (core ones are always expected)."""
    return [k for k in INDICATORS if k in cy.columns]
LOG_FLOOR = {"TWh": 0.1, "MtCO2e": 0.1}
GEO = dict(projection_type="natural earth", projection_rotation=dict(lon=0, lat=0), showframe=False, showcoastlines=False, showcountries=True,
           countrycolor="#9a9a9a", landcolor="#e3e3e3", bgcolor="rgba(0,0,0,0)", showocean=True, oceancolor="#f4f8fb")


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def _fmt(s: pd.Series, spec: str, unit: str = "") -> pd.Series:
    """Format numbers for hover text; missing -> 'n/a' (never 0)."""
    out = s.map(lambda v: "n/a" if pd.isna(v) else format(v, spec) + (f" {unit}" if unit else ""))
    return out


def prepare_map_data(cy: pd.DataFrame, years: list[int] | None = None, include_provisional: bool = False) -> pd.DataFrame:
    """Country-year rows that can go on a map: countries with an ISO code, complete years only."""
    d = cy.dropna(subset=["iso_3_code"]).copy()
    if not include_provisional:
        d = d[d["year"] <= C.LAST_COMPLETE_YEAR]
    years = years or list(range(MAP_START_YEAR, C.LAST_COMPLETE_YEAR + 1))
    d = d[d["year"].isin(years)]
    d = d.drop_duplicates(["iso_3_code", "year"])
    d["hover"] = hover_text(d)
    return d.reset_index(drop=True)


def hover_text(d: pd.DataFrame) -> pd.Series:
    """Country-level details shown when the mouse is over a country."""
    return ("<b>" + d["area"].astype(str) + "</b> (" + d["iso_3_code"].astype(str) + ", " + d["year"].astype(str) + ")"
            + "<br>Continent: " + d["continent"].fillna("n/a").astype(str)
            + "<br>Total generation: " + _fmt(d["total_generation"], ",.1f", "TWh")
            + "<br>Renewable share: " + _fmt(d["renewable_share"], ".1f", "%")
            + "<br>Fossil share: " + _fmt(d["fossil_share"], ".1f", "%")
            + "<br>Solar + wind: " + _fmt(d["wind_and_solar"], ",.1f", "TWh") + " (" + _fmt(d["wind_and_solar_share"], ".1f", "%") + ")"
            + "<br>Emissions: " + _fmt(d["emissions_total_mtco2e"], ",.1f", "MtCO2e")
            + "<br>Intensity: " + _fmt(d["emissions_intensity_gco2e_kwh"], ",.0f", "gCO2e/kWh")
            + ("<br>Net import dependence: " + _fmt(d["net_import_dependence"], ".0f", "% of demand")
               if "net_import_dependence" in d else "")
            + ("<br>Dominant source: " + d["dominant_source"].fillna("n/a").astype(str)
               if "dominant_source" in d else ""))


def colour_values(values: pd.Series, cfg: dict) -> pd.Series:
    """Log10 for skewed indicators (zero -> floor), unchanged otherwise. NaN stays NaN."""
    if not cfg.get("log"):
        return values.astype(float)
    floor = LOG_FLOOR[cfg["unit"]]
    return np.log10(values.astype(float).clip(lower=floor))


def colour_range(d: pd.DataFrame, key: str, cfg: dict) -> tuple[float, float]:
    """One fixed range for all years."""
    z = colour_values(d[key], cfg).dropna()
    if "rng" in cfg:
        return cfg["rng"]
    if cfg.get("log"):
        return float(z.min()), float(z.max())
    return 0.0, float(d[key].quantile(cfg.get("q", 1.0)))


def log_ticks(zmin: float, zmax: float, unit: str):
    vals = [10 ** k for k in range(math.ceil(zmin), math.floor(zmax) + 1)]
    return [math.log10(v) for v in vals], [f"{v:,.0f}" if v >= 1 else f"{v:g}" for v in vals]


def _colorbar(cfg: dict, zmin: float, zmax: float) -> dict:
    cb = dict(title=cfg["unit"], thickness=14, len=0.7)
    if cfg.get("log"):
        cb["tickvals"], cb["ticktext"] = log_ticks(zmin, zmax, cfg["unit"])
    return cb


def _wrap_annotations(fig, width: int = 150) -> None:
    """Long source notes are wrapped onto several lines so they are not clipped at the page edge."""
    import textwrap
    for a in fig.layout.annotations:
        if a.text and "<br>" not in a.text and len(a.text) > width:
            a.text = "<br>".join(textwrap.wrap(a.text, width))


def _save(fig, name: str) -> Path:
    _wrap_annotations(fig)
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    path = MAP_DIR / f"{name}.html"
    fig.write_html(path, include_plotlyjs="cdn", full_html=True, auto_play=False,
                   config={"displaylogo": False, "responsive": True})
    return path


# ----------------------------------------------------------------------------
# 1. animated map for one indicator
# ----------------------------------------------------------------------------
def make_year_map(cy: pd.DataFrame, key: str, years: list[int] | None = None):
    """Choropleth with year slider + play button. Returns a Plotly Figure."""
    import plotly.graph_objects as go

    cfg = INDICATORS[key]
    d = prepare_map_data(cy, years)
    d["_z"] = colour_values(d[key], cfg)
    zmin, zmax = colour_range(d, key, cfg)
    ys = sorted(d["year"].unique())

    def trace(y):
        s = d[d["year"] == y]
        return go.Choropleth(locations=s["iso_3_code"], locationmode="ISO-3", z=s["_z"], text=s["hover"],
                             hoverinfo="text", colorscale=cfg["scale"], zmin=zmin, zmax=zmax,
                             marker=dict(line=dict(color="#7a7a7a", width=0.3)),
                             colorbar=_colorbar(cfg, zmin, zmax))

    def title(y):
        return f"{cfg['label']} ({cfg['unit']}), {y}"

    frames = [go.Frame(data=[trace(y)], name=str(y), layout=go.Layout(title_text=title(y))) for y in ys]
    steps = [dict(method="animate", label=str(y), args=[[str(y)], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                                                      transition=dict(duration=0))]) for y in ys]
    fig = go.Figure(data=[trace(ys[-1])], frames=frames)
    fig.update_layout(
        title=dict(text=title(ys[-1]), x=0.02), geo=GEO, height=640, margin=dict(l=10, r=10, t=60, b=150),
        sliders=[dict(active=len(ys) - 1, steps=steps, x=0.12, len=0.85, y=0.02, currentvalue=dict(prefix="Year: "))],
        updatemenus=[dict(type="buttons", showactive=False, x=0.0, y=0.0, direction="left", buttons=[
            dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=600, redraw=True), fromcurrent=True,
                                                                  transition=dict(duration=0))]),
            dict(label="Pause", method="animate", args=[[None], dict(mode="immediate", frame=dict(duration=0, redraw=False))])])],
        annotations=[dict(text=SOURCE_NOTE, xref="paper", yref="paper", x=0, y=-0.30, showarrow=False,
                          font=dict(size=10, color="#555"), xanchor="left")])
    return fig


# ----------------------------------------------------------------------------
# 3. change map and 4. ETPI map
# ----------------------------------------------------------------------------
def change_table(cy: pd.DataFrame, start: int = C.GROWTH_START, end: int = C.LAST_COMPLETE_YEAR,
                 min_twh: float = C.MIN_TWH_FOR_SHARE_RANKING) -> pd.DataFrame:
    """Renewable share change (percentage points) for countries with data in both years and >= min_twh."""
    a = cy[cy["year"] == start].set_index("iso_3_code")
    b = cy[cy["year"] == end].set_index("iso_3_code")
    t = b[["area", "continent", "renewable_share", "total_generation"]].join(
        a[["renewable_share", "total_generation"]], rsuffix="_start", how="inner")
    t = t[(t["total_generation"] >= min_twh) & (t["total_generation_start"] >= min_twh)].dropna(
        subset=["renewable_share", "renewable_share_start"])
    t["change_pp"] = t["renewable_share"] - t["renewable_share_start"]
    return t.reset_index()


def make_change_map(cy: pd.DataFrame, start: int = C.GROWTH_START, end: int = C.LAST_COMPLETE_YEAR):
    import plotly.graph_objects as go
    t = change_table(cy, start, end)
    lim = float(min(40, t["change_pp"].abs().quantile(0.98)))
    hover = ("<b>" + t["area"] + "</b> (" + t["iso_3_code"] + ")<br>Renewable share " + str(start) + ": "
             + t["renewable_share_start"].round(1).astype(str) + "%<br>Renewable share " + str(end) + ": "
             + t["renewable_share"].round(1).astype(str) + "%<br>Change: " + t["change_pp"].round(1).astype(str) + " pp")
    fig = go.Figure(go.Choropleth(locations=t["iso_3_code"], locationmode="ISO-3", z=t["change_pp"].clip(-lim, lim),
                                  text=hover, hoverinfo="text", colorscale="RdBu", zmid=0, zmin=-lim, zmax=lim,
                                  marker=dict(line=dict(color="#7a7a7a", width=0.3)),
                                  colorbar=dict(title="pp", thickness=14, len=0.7)))
    fig.update_layout(title=dict(text=f"Change in renewable share of generation, {start} to {end} (percentage points)", x=0.02),
                      geo=GEO, height=600, margin=dict(l=10, r=10, t=60, b=60),
                      annotations=[dict(text=f"{SOURCE_NOTE} Only countries with at least {C.MIN_TWH_FOR_SHARE_RANKING:g} TWh in both years; "
                                             f"colours capped at +/-{lim:.0f} pp.", xref="paper", yref="paper", x=0, y=-0.1,
                                        showarrow=False, font=dict(size=10, color="#555"), xanchor="left")])
    return fig


def make_etpi_map(etpi: pd.DataFrame):
    import plotly.graph_objects as go
    t = etpi.dropna(subset=["iso_3_code"]).copy()
    hover = ("<b>" + t["area"] + "</b> (" + t["iso_3_code"] + ")<br>ETPI score: " + t["etpi"].round(1).astype(str)
             + " (rank " + t["rank"].astype(int).astype(str) + ")<br>Renewable share: " + t["renewable_share"].round(1).astype(str)
             + "%<br>Fossil share: " + t["fossil_share"].round(1).astype(str) + "%<br>Intensity: "
             + t["emissions_intensity_gco2e_kwh"].round(0).astype(int).astype(str) + " gCO2e/kWh")
    fig = go.Figure(go.Choropleth(locations=t["iso_3_code"], locationmode="ISO-3", z=t["etpi"], text=hover, hoverinfo="text",
                                  colorscale="RdYlGn", zmin=0, zmax=100, marker=dict(line=dict(color="#7a7a7a", width=0.3)),
                                  colorbar=dict(title="Score", thickness=14, len=0.7)))
    fig.update_layout(title=dict(text="Energy Transition Performance Index (0-100, higher = further along), 2024", x=0.02),
                      geo=GEO, height=600, margin=dict(l=10, r=10, t=60, b=60),
                      annotations=[dict(text="ETPI = equal-weight mean of scaled renewable share, 5-year renewable-share change, "
                                             "fossil share (inverted) and emissions intensity (inverted). See docs/methodology.md. "
                                             "Grey = excluded (too small or incomplete).", xref="paper", yref="paper", x=0, y=-0.1,
                                        showarrow=False, font=dict(size=10, color="#555"), xanchor="left")])
    return fig


# ----------------------------------------------------------------------------
# 2. explorer page (indicator drop-down + year slider), data embedded as compact JSON
# ----------------------------------------------------------------------------
def explorer_payload(cy: pd.DataFrame) -> dict:
    """Compact data for the explorer page: matrices[indicator][year_index][country_index]."""
    d = prepare_map_data(cy)
    years = sorted(d["year"].unique())
    meta = d.drop_duplicates("iso_3_code").sort_values("iso_3_code")
    isos = meta["iso_3_code"].tolist()
    names = meta["area"].tolist()
    conts = meta["continent"].fillna("n/a").tolist()
    keys = available_indicators(d)
    hover_keys = ["total_generation", "renewable_share", "fossil_share", "wind_and_solar", "wind_and_solar_share",
                  "emissions_total_mtco2e", "emissions_intensity_gco2e_kwh"]
    if "net_import_dependence" in d:
        hover_keys.append("net_import_dependence")
    cols = sorted(set(keys) | set(hover_keys))
    full = (d.set_index(["year", "iso_3_code"])[cols]
            .reindex(pd.MultiIndex.from_product([years, isos], names=["year", "iso_3_code"])))
    data = {}
    for k in cols:
        m = full[k].to_numpy(dtype=float).reshape(len(years), len(isos))
        data[k] = [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in m]
    ranges = {}
    for k in keys:
        cfg = INDICATORS[k]
        zmin, zmax = colour_range(d, k, cfg)
        ranges[k] = [float(zmin), float(zmax)]
    cfgs = {k: dict(label=INDICATORS[k]["label"], unit=INDICATORS[k]["unit"], scale=INDICATORS[k]["scale"],
                    log=bool(INDICATORS[k].get("log")), floor=LOG_FLOOR.get(INDICATORS[k]["unit"], 0), range=ranges[k])
            for k in keys}
    return dict(years=[int(y) for y in years], iso=isos, names=names, continents=conts, data=data, cfg=cfgs,
                hover_keys=hover_keys)


EXPLORER_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Global electricity explorer map</title>
<script src="https://cdn.plot.ly/plotly-__PLOTLY_VERSION__.min.js"></script>
<style>
 body{font-family:Arial,Helvetica,sans-serif;margin:0;padding:12px 16px;color:#222}
 h1{font-size:20px;margin:0 0 8px}
 .controls{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-bottom:6px}
 select,button{font-size:14px;padding:4px 8px}
 input[type=range]{width:300px}
 #yearlabel{font-weight:bold;min-width:42px;display:inline-block}
 .note{font-size:12px;color:#555;margin-top:4px}
</style></head><body>
<h1>Global electricity explorer: choose an indicator and a year</h1>
<div class="controls">
 <label>Indicator <select id="ind"></select></label>
 <label>Year <input type="range" id="yr" min="0" max="0" step="1"> <span id="yearlabel"></span></label>
 <button id="play">Play</button>
</div>
<div id="map" style="width:100%;height:600px"></div>
<div class="note">__NOTE__</div>
<script>
const D = __DATA__;
const el = id => document.getElementById(id);
const sel = el('ind'), yr = el('yr');
Object.keys(D.cfg).forEach(k => { const o = document.createElement('option'); o.value = k; o.textContent = D.cfg[k].label + ' (' + D.cfg[k].unit + ')'; sel.appendChild(o); });
sel.value = Object.keys(D.cfg)[0];
yr.max = D.years.length - 1; yr.value = D.years.length - 1;
const f = (v, d, u) => v === null || v === undefined ? 'n/a' : v.toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d}) + (u ? ' ' + u : '');
function zvals(key, yi) {
  const c = D.cfg[key];
  return D.data[key][yi].map(v => v === null ? null : (c.log ? Math.log10(Math.max(v, c.floor)) : v));
}
function hover(yi) {
  const g = k => D.data[k][yi];
  return D.iso.map((iso, i) => '<b>' + D.names[i] + '</b> (' + iso + ', ' + D.years[yi] + ')'
    + '<br>Continent: ' + D.continents[i]
    + '<br>Total generation: ' + f(g('total_generation')[i], 1, 'TWh')
    + '<br>Renewable share: ' + f(g('renewable_share')[i], 1, '%')
    + '<br>Fossil share: ' + f(g('fossil_share')[i], 1, '%')
    + '<br>Solar + wind: ' + f(g('wind_and_solar')[i], 1, 'TWh') + ' (' + f(g('wind_and_solar_share')[i], 1, '%') + ')'
    + '<br>Emissions: ' + f(g('emissions_total_mtco2e')[i], 1, 'MtCO2e')
    + '<br>Intensity: ' + f(g('emissions_intensity_gco2e_kwh')[i], 0, 'gCO2e/kWh')
    + (D.data.net_import_dependence ? '<br>Net import dependence: ' + f(g('net_import_dependence')[i], 0, '% of demand') : ''));
}
function logTicks(lo, hi) {
  const vals = [], txt = [];
  for (let k = Math.ceil(lo); k <= Math.floor(hi); k++) { vals.push(k); txt.push((Math.pow(10, k)).toLocaleString('en-US', {maximumFractionDigits: 1})); }
  return {vals, txt};
}
function draw() {
  const key = sel.value, yi = +yr.value, c = D.cfg[key];
  el('yearlabel').textContent = D.years[yi];
  const cb = {title: {text: c.unit}, thickness: 14, len: 0.7};
  if (c.log) { const t = logTicks(c.range[0], c.range[1]); cb.tickvals = t.vals; cb.ticktext = t.txt; }
  const trace = {type: 'choropleth', locationmode: 'ISO-3', locations: D.iso, z: zvals(key, yi), text: hover(yi),
    hoverinfo: 'text', colorscale: c.scale, zmin: c.range[0], zmax: c.range[1], colorbar: cb,
    marker: {line: {color: '#7a7a7a', width: 0.3}}};
  const layout = {title: {text: c.label + ' (' + c.unit + '), ' + D.years[yi], x: 0.02}, margin: {l: 10, r: 10, t: 50, b: 10},
    geo: {projection: {type: 'natural earth', rotation: {lon: 0, lat: 0}}, showframe: false, showcoastlines: false, showcountries: true,
          countrycolor: '#9a9a9a', landcolor: '#e3e3e3', showocean: true, oceancolor: '#f4f8fb', bgcolor: 'rgba(0,0,0,0)'}};
  Plotly.react('map', [trace], layout, {responsive: true, displaylogo: false});
}
let timer = null;
el('play').onclick = () => {
  if (timer) { clearInterval(timer); timer = null; el('play').textContent = 'Play'; return; }
  el('play').textContent = 'Pause';
  if (+yr.value >= D.years.length - 1) yr.value = 0;
  timer = setInterval(() => {
    if (+yr.value >= D.years.length - 1) { clearInterval(timer); timer = null; el('play').textContent = 'Play'; return; }
    yr.value = +yr.value + 1; draw();
  }, 600);
};
sel.onchange = draw; yr.oninput = draw; draw();
</script></body></html>
"""


def make_explorer(cy: pd.DataFrame, name: str = "world_map_explorer") -> Path:
    import plotly
    payload = explorer_payload(cy)
    html = (EXPLORER_TEMPLATE.replace("__PLOTLY_VERSION__", _plotlyjs_version(plotly))
            .replace("__NOTE__", SOURCE_NOTE + " Colours use the same scale in every year. Log colour scales for generation and emissions.")
            .replace("__DATA__", json.dumps(payload, separators=(",", ":"))))
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    path = MAP_DIR / f"{name}.html"
    path.write_text(html, encoding="utf-8")
    return path


def _plotlyjs_version(plotly_module) -> str:
    try:
        from plotly.offline import get_plotlyjs_version
        return get_plotlyjs_version()
    except Exception:  # pragma: no cover
        return "2.35.2"


# ----------------------------------------------------------------------------
# 5. landing page + one call that makes everything
# ----------------------------------------------------------------------------
def write_index(files: dict[str, str]) -> Path:
    items = "\n".join(f'<li><a href="{f}">{t}</a></li>' for f, t in files.items())
    html = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Global electricity maps</title>
<style>body{{font-family:Arial,sans-serif;max-width:760px;margin:30px auto;padding:0 16px;color:#222}}li{{margin:6px 0}}</style></head>
<body><h1>Global electricity: interactive world maps</h1>
<p>Start with the <b>explorer</b>, which has an indicator drop-down and a year slider. The other maps focus on one indicator each.</p>
<ul>{items}</ul>
<p style="font-size:13px;color:#555">{SOURCE_NOTE} Country shares are shares of each country's own generation. Group rows
(World, G20, OECD, ...) overlap and are never mapped. Missing values are shown in grey, never as zero.</p></body></html>"""
    path = MAP_DIR / "index.html"
    path.write_text(html, encoding="utf-8")
    return path


def make_all_maps(cy: pd.DataFrame, etpi: pd.DataFrame | None = None, advanced: dict | None = None) -> list[Path]:
    """Build every map and the landing page. Returns the list of files written."""
    MAP_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    links: dict[str, str] = {}
    p = make_explorer(cy)
    paths.append(p)
    links[p.name] = "Explorer: choose indicator and year (recommended starting point)"
    for key in available_indicators(cy):
        cfg = INDICATORS[key]
        p = _save(make_year_map(cy, key), f"map_{key}_by_year")
        paths.append(p)
        links[p.name] = f"{cfg['label']} ({cfg['unit']}): animated by year, 2000-2024"
    p = _save(make_change_map(cy), "map_renewable_share_change_2015_2024")
    paths.append(p)
    links[p.name] = "Change in renewable share, 2015 to 2024 (percentage points)"
    if etpi is not None and len(etpi):
        p = _save(make_etpi_map(etpi), "map_energy_transition_index_2024")
        paths.append(p)
        links[p.name] = "Energy Transition Performance Index, 2024"
    if advanced:
        from . import maps_advanced as MA     # lazy import (maps_advanced imports this module)
        ps, extra_links = MA.make_advanced_maps(cy, advanced)
        paths.extend(ps)
        links.update(extra_links)
    paths.append(write_index(links))
    return paths
