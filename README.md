# Global Electricity Generation, Renewable Energy and Carbon Emissions Analysis

An end-to-end, reproducible Python analytics project on global yearly electricity data (1985-2025; 2025 is provisional
and excluded from analysis): data profiling, quality checks, cleaning, exploratory analysis, statistics, country / regional /
group benchmarking, an Energy Transition Performance Index, forecasting, **machine-learning segmentation, emissions
decomposition, convergence, structural-change and anomaly analysis**, interactive world maps, an HTML dashboard and reporting.

Developed and tested in **Google Colab**; every script, notebook, output and document is in this repository.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<your-username>/global-electricity-analysis/blob/main/notebooks/00_run_full_pipeline.ipynb)
*(replace `<your-username>` after you push the repository)*

**Live pages (after enabling GitHub Pages, see below):** `https://<your-username>.github.io/global-electricity-analysis/`
(dashboard: `dashboard.html`; maps: `maps/`).

## Questions
1. Which countries added the most solar and wind between 2015 and 2024?
2. How different is Africa's electricity mix from the rest of the world?
3. Is a higher renewable share linked to lower emissions per kWh?
4. Which countries have made the most progress in the energy transition?
5. What drove the change in electricity emissions: more generation, a cleaner mix, or cleaner fossil generation?
6. Which kinds of electricity systems exist, and are countries converging on renewables?
7. What would a simple, tested continuation of past trends look like?

## Quick start

**Google Colab (no install):** open `COLAB_02_START_HERE_advanced_all_in_one.ipynb` (it writes every file, asks for the CSV,
runs the pipeline, runs the tests, shows the maps and builds a GitHub zip), or open `notebooks/00_run_full_pipeline.ipynb`
after cloning the repository.

**Local:**
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# put release_generation_yearly_global.csv in data/raw/
python run_pipeline.py                         # raw -> cleaned -> tables -> analysis -> advanced -> figures -> maps -> dashboard -> reports
python run_pipeline.py --skip-figures --skip-maps   # faster, tables and reports only
python tools/make_notebooks.py --execute       # (re)build the phase notebooks
python -m pytest -q                            # 62 tests
```
To update with a new data release: replace the file in `data/raw/` and run `python run_pipeline.py`.

## Data
`release_generation_yearly_global.csv`: 104,169 rows x 24 columns; one row = one area, one year, one electricity source
(224 areas: 209 countries/economies + 15 regions/groups; 17 sources; 1985-2025).
The file appears to be Ember's yearly electricity data (it has an "Ember region" column): **check and credit the original
source and licence here before publishing.** The file is ~16 MB; if you prefer not to commit it, remove it from git and
describe where to download it.

## Method in one paragraph
Three layers (raw, cleaned, analytical), all built by code. Countries and groups are never mixed in totals; individual
sources and totals are never added together; Demand and Net imports are not generation; negative net imports are kept;
missing values are never filled with zero; membership flags are *current* membership; 2025 is provisional and excluded
from rankings, growth, models and maps; long trends use a balanced panel; all 209 ISO 3 codes are validated against the
ISO 3166-1 list (Kosovo's user-assigned `XKX` is accepted explicitly). Details: [`docs/methodology.md`](docs/methodology.md).

## Project map (phase -> code)
| Phase | What | Where |
|---|---|---|
| 0 | Setup | `requirements.txt`, folder structure, `.github/workflows/tests.yml` |
| 1 | Understand the data | `notebooks/01_data_understanding.ipynb`, `docs/data_dictionary.md` |
| 2 | Quality | `src/checks.py`, `src/iso3.py`, `notebooks/02_data_quality.ipynb`, `docs/data_quality_report.md` |
| 3 | Cleaning, layers | `src/cleaning.py`, `data/processed/processing_log.csv` |
| 4 | Analytical tables | `src/tables.py`, `data/analytical/` |
| 5 | EDA | `notebooks/05_eda.ipynb` |
| 6 | Comparisons | `src/analysis.py`, `notebooks/06_comparisons.ipynb` |
| 7 | Statistics | `notebooks/07_statistics.ipynb` |
| 8 | Index | `notebooks/08_transition_index.ipynb` |
| 9 | Forecasting | `notebooks/09_forecasting.ipynb` |
| 10 | Charts | `src/plots.py`, `outputs/figures/` |
| 10b | Interactive world maps | `src/maps.py`, `src/maps_advanced.py`, `notebooks/10_world_maps.ipynb`, `docs/maps/*.html` |
| 11 | Dashboard (HTML) and Power BI feed | `src/dashboard.py`, `docs/dashboard.html`, `outputs/powerbi/*.csv` |
| 12 | Tests and docs | `tests/`, `docs/` |
| 13 | Report | `outputs/reports/key_figures.csv`, `executive_summary_DRAFT.md` |
| 14 | Clustering and segmentation | `src/advanced.py::cluster_countries`, `notebooks/11_advanced_analytics.ipynb` |
| 15 | Emissions decomposition (LMDI) | `src/advanced.py::lmdi_decomposition` |
| 16 | Convergence and diversification | `src/advanced.py::beta_convergence`, `diversification` |
| 17 | Structural change, coal peaks | `src/advanced.py::trend_breaks`, `coal_peak` |
| 18 | Anomaly detection | `src/advanced.py::detect_anomalies` |
| 19 | Time-series diagnostics | `src/advanced.py::time_series_diagnostics` |

## Interactive world maps (`docs/maps/`)
Python + Pandas + Plotly + validated ISO 3 codes. Hover shows continent, generation, renewable and fossil share, solar+wind,
emissions, intensity, net import dependence and dominant source. Grey = no data (never shown as zero); colours are fixed
across years; 2025 is not shown.

| File | What it shows |
|---|---|
| `world_map_explorer.html` | One map with an **indicator drop-down**, a **year slider (2000-2024)** and a play button |
| `map_<indicator>_by_year.html` | Animated map per indicator: generation, renewable / fossil / clean / coal share, solar+wind generation and share, emissions, intensity, net import dependence, diversification |
| `map_country_clusters_2024.html` | Machine-learning country clusters of electricity mixes |
| `map_dominant_source_by_year.html` | Largest individual source per country, animated by year |
| `map_*_change_2015_2024.html` | Change since 2015: renewable share, fossil share, solar+wind share, emissions intensity |
| `map_coal_peak_year.html` | Year each country's coal generation peaked |
| `map_energy_transition_index_2024.html` | Energy Transition Performance Index |
| `country_comparison.html` | Pick several countries and an indicator, compare 2000-2024 lines |
| `index.html` | Landing page |

**Publish on GitHub Pages:** repository *Settings > Pages > Build and deployment > Deploy from a branch > `main` / `/docs`*.

## Main findings (2024, produced by the pipeline; see `outputs/reports/`)
- World generation: 31,121 TWh (15,325 TWh in 2000). Renewables 31.8% (18.7% in 2000), clean 40.7%, fossil 59.3%; solar 7.1%, wind 8.1%.
- Coal: 34.2% of generation but about 65% of electricity emissions (14,702 MtCO2e in total; 472 gCO2e/kWh).
- Renewable share and emissions intensity are strongly negatively correlated across countries (Spearman about -0.88, n=159): expected by construction, not a causal claim.
- Africa: 975 TWh, 25.8% renewables, 73.4% fossil; its 49 countries with 2024 data differ greatly.
- Seven country segments by electricity mix (K-means, silhouette 0.42): gas-led (32), hydro-led (29), oil and other fossil-led (21), coal-led (16), solar + wind-led (13), nuclear-led (12), mixed (8).
- Emissions decomposition, 184 countries with data in 2015 and 2024: generation growth added about 4,225 MtCO2e, a lower fossil share removed about 1,990 and cleaner fossil generation about 346, a net rise of about 1,888 MtCO2e.
- Renewable shares are converging slowly: countries that started lower gained faster (beta slope -0.010 pp/year per pp, n=140), and the spread across countries fell from 35.0 to 31.5 percentage points (2000 to 2024).

![Renewables vs fossil](outputs/figures/03_renewable_vs_fossil_share.png)
![Coal](outputs/figures/13_coal_generation_vs_emissions_share.png)
![ETPI](outputs/figures/19_etpi_ranking.png)

## Limits
Coverage changes before 2000; countries are not independent; membership flags are current; small-country effects;
no population or GDP in the file (per-person analysis needs an outside source: Extension A); the ETPI ranking is sensitive to
weights at the top; trend-break p-values are optimistic (the break year is searched); forecasts continue past trends and are not predictions.

## Folder structure
```
data/raw  data/processed  data/analytical   notebooks/   src/   tests/   tools/   docs/{maps}   outputs/{figures,reports,powerbi}   dashboard/
```
