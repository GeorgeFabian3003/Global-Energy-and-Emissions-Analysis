"""Generate the phase notebooks in notebooks/ from the tested code in src/.

    python tools/make_notebooks.py            # write unexecuted notebooks
    python tools/make_notebooks.py --execute  # also run them (slow: ~1 min) and save the outputs

Notebooks stay thin on purpose: logic lives in src/ (tested), notebooks explain and show it.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = '''import sys
from pathlib import Path
try:                                    # normal case: notebook sits inside the project
    from src.notebook_helpers import setup
except ModuleNotFoundError:             # notebook opened from notebooks/ or elsewhere
    sys.path.insert(0, str(next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src").exists())))
    from src.notebook_helpers import setup
ROOT = setup()
import pandas as pd, numpy as np, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
from src import config as C, analysis as A, plots as P, checks as K, maps as M
from src.notebook_helpers import load_all, show_figure
df, cy, gy, snap = load_all()
print("Project root:", ROOT, "| cleaned rows:", len(df), "| countries in 2024:", len(snap))'''

NOTES = "**Your interpretation.** Write one or two sentences here saying what the result above shows and what it cannot show."


def md(t): return nbf.v4.new_markdown_cell(t)
def code(t): return nbf.v4.new_code_cell(t)


def build(name, title, intro, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = [md(f"# {title}\n\n{intro}"), code(SETUP)]
    for kind, text in cells:
        nb.cells.append(md(text) if kind == "md" else code(text))
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return name, nb


NBS = [
 build("01_data_understanding", "Phase 1: Get and understand the data",
  "What one row means, which columns exist, how coverage grows. No cleaning or analysis yet.",
  [("code", "raw = pd.read_csv(C.RAW_CSV)\nprint(raw.shape)\nraw.info()"),
   ("md", "Each row is **one area, one year and one electricity source**."),
   ("code", "for col in ['Area type', 'Electricity source', 'Continent', 'Ember region']:\n    print(col, '->', list(raw[col].dropna().unique())[:20], '\\n')\nprint('Years:', raw['Year'].min(), '-', raw['Year'].max())"),
   ("md", "### Three kinds of rows, three kinds of sources\nCountries vs regions/groups (`Area type`); individual sources vs totals vs Demand/Net imports."),
   ("code", "print('Individual:', C.INDIVIDUAL); print('Totals:', C.TOTALS); print('Other:', C.OTHER)\nraw['Area type'].value_counts()"),
   ("code", "print(raw.groupby('Electricity source')['Year'].agg(['min', 'max']))"),
   ("md", "### Coverage grows over time"),
   ("code", "cov = raw[(raw['Area type'] == 'Country or economy') & (raw['Electricity source'] == 'Total generation')].groupby('Year')['Area'].nunique()\ncov.plot(figsize=(8, 3), title='Countries with total generation, by year'); plt.show()\ncov.loc[[1985, 1990, 2000, 2010, 2024, 2025]]"),
   ("md", "### Data dictionary\nWritten to `docs/data_dictionary.md` by the pipeline."),
   ("code", "from src.reporting import data_dictionary\ndata_dictionary(raw)"),
   ("md", NOTES)]),
 build("02_data_quality", "Phase 2: Profile and check quality",
  "Every check returns pass/fail with a message. The same checks run as automated tests.",
  [("code", "from src import checks as K\nresults = K.run_all_checks(df)\nresults[['name', 'passed', 'n_issues', 'message']]"),
   ("md", "A failed check is a **finding**, not an error. `no_extreme_jumps` flags Germany 1990 (a series break after reunification): do not compute growth across it."),
   ("code", "K.missing_report(df).head(10)"),
   ("code", "K.missing_by(df, 'capacity_gw', 'electricity_source')"),
   ("md", "### Countries versus the World row"),
   ("code", "K.country_vs_world(df).tail(8)"),
   ("md", "### Coverage by year and OECD late joiners"),
   ("code", "K.coverage_by_year(df).loc[[1985, 1990, 2000, 2010, 2024, 2025]]"),
   ("code", "K.oecd_late_joiners(df)"),
   ("md", NOTES)]),
 build("05_eda", "Phase 5: Exploratory data analysis",
  "Plain charts, one sentence of interpretation under each. Countries only for rankings; 2025 excluded.",
  [("md", "## A. Global generation"),
   ("code", "from src import plots as P\nfor f in (P.global_generation_trend, P.generation_by_source):\n    show_figure(f(df))"),
   ("code", "from src import analysis as A\nranks = A.rankings(snap, cy)\ntop = ranks['total_generation'].head(10)\ntop['share_of_countries_total_%'] = (top['total_generation'] / snap['total_generation'].sum() * 100).round(1)\ntop"),
   ("md", NOTES),
   ("md", "## B. Renewables"),
   ("code", "show_figure(P.renewable_vs_fossil(df)); show_figure(P.renewable_growth(df))\ndisplay(ranks['renewable_share'].head(10)); display(ranks['renewable_generation'].head(10))"),
   ("md", "Two different lists: **share** (small hydro-rich systems lead) versus **absolute generation** (large economies lead)."),
   ("md", "## C. Fossil fuels"),
   ("code", "ranks['fossil_share'].head(10)"),
   ("code", "bp = pd.read_csv(C.ANALYTICAL_DIR / 'balanced_panel_2000_2024.csv')\nA.peak_years(bp, 'fossil').sort_values('fall_from_peak_pct').head(10)"),
   ("md", "## D. Emissions"),
   ("code", "show_figure(P.emissions_by_source(df)); show_figure(P.coal_share_vs_emissions(df))\nshow_figure(P.intensity_by_country(snap))"),
   ("md", "## E. Demand and capacity"),
   ("code", "show_figure(P.demand_vs_generation(gy)); show_figure(P.capacity_vs_generation(df))\nA.capacity_coverage(cy)"),
   ("code", "display(ranks['net_importers'].head(8)); display(ranks['net_exporters'].head(8))"),
   ("md", NOTES)]),
 build("06_comparisons", "Phase 6: Country, regional and group comparisons",
  "Same year (2024) and same definitions for every group. Group shares are generation-weighted, shown beside the median country.",
  [("code", "A.group_comparison(snap)"),
   ("md", "Groups **overlap** (G20, OECD, continents ...). They are compared side by side and never summed."),
   ("code", "tiers = A.classify_quartiles(snap)\nprint(tiers.attrs['rule'])\ntiers['tier'].value_counts()"),
   ("code", "A.africa_inside(snap).head(15)"),
   ("code", "A.g7_story(cy)"),
   ("code", "A.solar_wind_added(cy)"),
   ("code", "show_figure(P.regional_comparison(cy)); show_figure(P.g20_comparison(snap)); show_figure(P.oecd_vs_non_oecd(cy))"),
   ("md", NOTES)]),
 build("07_statistics", "Phase 7: Statistical analysis",
  "Spearman beside Pearson, effect sizes beside p-values, sample sizes always reported. Correlation is not causation.",
  [("code", "from src import analysis as A\nA.correlation_table(snap)"),
   ("code", "for f in P.scatter_correlations(snap):\n    show_figure(f)"),
   ("code", "A.group_tests(snap)"),
   ("code", "pd.DataFrame([A.kruskal(snap)])"),
   ("code", "bp = pd.read_csv(C.ANALYTICAL_DIR / 'balanced_panel_2000_2024.csv')\nA.takeoff_year(bp, 'solar_share', 1.0).head(15)"),
   ("md", "### Limits\nChanging coverage, non-independent countries, current membership flags, small-country effects.\n\n" + NOTES)]),
 build("08_transition_index", "Phase 8: Energy Transition Performance Index (ETPI)",
  "Open, simple, repeatable. Indicators are capped at the 5th/95th percentile, min-max scaled to 0-100, equal weights.",
  [("code", "from src import analysis as A\ninputs, excluded = A.etpi_inputs(cy)\netpi = A.etpi_score(inputs)\nprint(len(etpi), 'countries ranked;', len(excluded), 'excluded')\netpi[['rank', 'area', 'etpi', 'renewable_share', 'fossil_share', 'emissions_intensity_gco2e_kwh']].head(15)"),
   ("code", "excluded.head(10)"),
   ("md", "### Sensitivity: do rankings survive other weights, windows and minimum sizes?"),
   ("code", "sens, movers = A.etpi_sensitivity(cy)\ndisplay(sens); display(movers)"),
   ("md", NOTES)]),
 build("09_forecasting", "Phase 9: Forecasting",
  "Trained to 2024 only. Last five years held out. Every model must beat the naive baseline. Continuation of past trends, not prediction.",
  [("code", "from src import analysis as A\nacc, fc = A.run_forecasts(cy, gy)\nbest = acc.sort_values('mae').groupby(['entity', 'variable']).head(1)\nbest[['entity', 'variable', 'model', 'mae', 'mape_pct', 'beats_naive']].round(2)"),
   ("code", "from src import plots as P\nshow_figure(P.forecast_chart(cy, gy, fc, acc))"),
   ("md", "The 2020-2024 test window contains the COVID-19 shock, which no trend model can foresee.\n\n" + NOTES)]),
 build("10_world_maps", "Phase 10b: Interactive world maps",
  "Plotly choropleths matched on ISO 3 codes. Countries only; grey = no data; 2025 not shown. HTML files are written to `docs/maps/`.",
  [("code", "from src import maps as M\nfrom src import advanced as AD\nadv = AD.run_advanced(cy, gy, snap)\ncye = adv['country_year_enriched']\npaths = M.make_all_maps(cye, pd.read_csv(C.ANALYTICAL_DIR / 'etpi_ranking.csv'), adv)\n[p.name for p in paths]"),
   ("md", "### Explorer (indicator drop-down + year slider)\nIn Colab or Jupyter the map shows below. On GitHub, open the HTML file through GitHub Pages (see README)."),
   ("code", "from IPython.display import HTML, display\ndisplay(HTML((M.MAP_DIR / 'world_map_explorer.html').read_text(encoding='utf-8')))"),
   ("md", "### One animated map: renewable share by year"),
   ("code", "M.make_year_map(cy, 'renewable_share').show()"),
   ("md", "### Change in renewable share, 2015 to 2024"),
   ("code", "M.make_change_map(cy).show()\nM.change_table(cy).sort_values('change_pp', ascending=False).head(10)"),
   ("md", NOTES)]),
 build("11_advanced_analytics", "Phases 14-19: Advanced analytics",
  "Machine-learning segmentation, emissions decomposition (LMDI), convergence, diversification, structural change, anomalies, time-series diagnostics. Countries only, 2025 excluded.",
  [("code", "from src import advanced as AD\nadv = AD.run_advanced(cy, gy, snap)\nlist(adv)"),
   ("md", "### 1. Country segments (K-means on mix shares and emissions intensity)\nk is chosen by silhouette score; cluster 0 is the largest."),
   ("code", "display(adv['cluster_selection'].round(3)); display(adv['cluster_centroids'].round(1))"),
   ("code", "import plotly.express as px\npx.scatter(adv['clusters'], x='pc1', y='pc2', color='cluster_name', hover_name='area', title='PCA view of the clusters')"),
   ("md", "### 2. What drove the change in electricity emissions? (additive LMDI)\nActivity + fossil share + carbon intensity add up exactly to the total change."),
   ("code", "adv['decomp_world'].round(1)"),
   ("code", "adv['decomp_countries'].head(8).round(1)"),
   ("md", "### 3. Convergence of renewable shares\nNegative beta = countries that started lower gained faster. Not a causal statement."),
   ("code", "display(adv['beta_convergence'].round(4)); adv['sigma_convergence'].iloc[[0, 12, -1]].round(2)"),
   ("md", "### 4. Diversification and net import dependence (2024)"),
   ("code", "display(adv['diversification_2024'].head(10).round(2)); adv['net_import_dependence_2024'].head(10).round(1)"),
   ("md", "### 5. Structural change and coal peaks\nBreak years are screening candidates (searched, so p-values are optimistic)."),
   ("code", "display(adv['trend_breaks'].query('strong').head(10).round(2)); adv['coal_peak'].head(10).round(1)"),
   ("md", "### 6. Anomaly candidates\nTwo detectors: robust z-score and Isolation Forest. Rows flagged by both are review candidates (series breaks, COVID-19, outages), not errors."),
   ("code", "adv['anomalies'].query('n_flags == 2').head(15).round(1)"),
   ("md", "### 7. Time-series diagnostics (World, ADF)"),
   ("code", "adv['ts_diagnostics'].round(3)"),
   ("md", NOTES)]),
]


def build_entry():
    nb = nbf.v4.new_notebook()
    nb.cells = [
        md("# Global Electricity Analysis: run the full pipeline (Google Colab or local)\n\n"
           "Runtime > Run all. Steps: get the project, make sure the CSV is present, run the pipeline "
           "(cleaning, checks, tables, statistics, index, forecasts, charts, **interactive world maps**), run the tests."),
        code("import os, sys, subprocess\nfrom pathlib import Path\nIN_COLAB = 'google.colab' in sys.modules\n"
             "REPO_URL = 'https://github.com/<your-username>/global-electricity-analysis.git'   # <- put your repository here\n"
             "if IN_COLAB and not Path('/content/global-electricity-analysis/src').exists():\n"
             "    subprocess.run(['git', 'clone', REPO_URL, '/content/global-electricity-analysis'], check=True)\n"
             "if IN_COLAB:\n    os.chdir('/content/global-electricity-analysis')\n"
             "else:\n    while not Path('src/config.py').exists() and Path.cwd() != Path.cwd().parent: os.chdir('..')\n"
             "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-r', 'requirements.txt'], check=True)\n"
             "print('Working in', Path.cwd())"),
        code("RAW = Path('data/raw/release_generation_yearly_global.csv')\nRAW.parent.mkdir(parents=True, exist_ok=True)\n"
             "if not RAW.exists():\n    if IN_COLAB:\n        from google.colab import files\n        up = files.upload()   # choose release_generation_yearly_global.csv\n"
             "        Path(next(iter(up))).replace(RAW)\n    else:\n        raise FileNotFoundError('Put the CSV in data/raw/')\n"
             "print('CSV ready:', round(RAW.stat().st_size / 1e6, 1), 'MB')"),
        code("import run_pipeline\nout = run_pipeline.main()"),
        code("r = subprocess.run([sys.executable, '-m', 'pytest', '-q'], capture_output=True, text=True)\nprint(r.stdout[-1500:])\nassert r.returncode == 0"),
        md("## Look at the results"),
        code("import pandas as pd\nfrom IPython.display import HTML, display\npd.set_option('display.width', 200); pd.set_option('display.max_colwidth', 120)\n"
             "display(out['checks'][['name', 'passed', 'n_issues', 'message']]); display(out['key_figures'])"),
        md("## Interactive world map explorer (indicator drop-down + year slider)"),
        code("from src import maps as M\ndisplay(HTML((M.MAP_DIR / 'world_map_explorer.html').read_text(encoding='utf-8')))"),
    ]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return "00_run_full_pipeline", nb


def main(execute=False):
    NB_DIR.mkdir(exist_ok=True)
    NBS.insert(0, build_entry())
    for name, nb in NBS:
        path = NB_DIR / f"{name}.ipynb"
        nbf.write(nb, path)
        print("wrote", path.relative_to(ROOT))
    if execute:
        from nbconvert.preprocessors import ExecutePreprocessor
        for name, _ in NBS:
            if name.startswith('00_'):
                continue          # the Colab entry notebook uploads/clones: run it in Colab
            path = NB_DIR / f"{name}.ipynb"
            nb = nbf.read(path, as_version=4)
            ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": str(NB_DIR)}})
            nbf.write(nb, path)
            print("executed", path.name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--execute", action="store_true")
    main(ap.parse_args().execute)
