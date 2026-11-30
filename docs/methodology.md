# Methodology

All numbers are produced by code in `src/` and `run_pipeline.py`. The raw CSV is never edited.

## Layers
1. **Raw**: `data/raw/release_generation_yearly_global.csv` (read-only).
2. **Cleaned**: `data/processed/electricity_cleaned.parquet`, built by `src/cleaning.py::run_cleaning`.
3. **Analytical**: `data/analytical/*.csv`, built by `src/tables.py` (country-year, group-year, balanced panel 2000-2024, 2024 snapshot, labels).

## Cleaning rules
- Column names to `lowercase_with_underscores`; year integer; flags boolean; text stripped. No value is changed.
- Missing values stay missing (a missing capacity is not zero). Negative Net imports are valid (net exporter) and kept.
- Helper columns: `source_type` (individual / total / other), `source_key`, `is_country`, `is_provisional` (2025), `in_balanced_sample`, `oecd_member_in_year`.
- Every step is recorded in `data/processed/processing_log.csv`. Nothing is silently deleted.

## Definitions
- **Individual sources**: Solar, Wind, Hydro, Bioenergy, Other renewables, Nuclear, Coal, Gas, Other fossil. **Totals**: Wind and solar; Hydro, bioenergy and other renewables; Renewables; Clean; Fossil; Total generation. **Other**: Demand, Net imports. Individuals and totals are never added together.
- **Shares** (%) are calculated as source / Total generation x 100 and verified against the dataset's own share column (max difference 0.04 pp for countries >= 1 TWh).
- **Group shares** are weighted (sum of numerators / sum of denominators), reported next to the median country.
- **Emissions intensity** of a group = emissions / generation x 1000 (gCO2e/kWh).
- **Capacity factor** = generation (TWh) x 1000 / (capacity GW x hours in year).
- **Region system**: Continent (one label per country, no overlap).
- **Membership flags** (EU, OECD, G20, G7, ASEAN) are *current* membership. For OECD-over-time charts a year-aware flag is built from the join years of post-1990 members (`config.OECD_JOIN_AFTER_1990`).

## Rules for countries, groups and years
- Totals and rankings use countries only. Groups overlap and are only compared side by side.
- 2025 is provisional (95 countries vs 194 in 2024): excluded from rankings, growth, the index and forecasts.
- Long trends use the balanced panel (same 192 countries every year 2000-2024) or published World rows.
- Shares are ranked only for countries with at least 1 TWh. Growth rankings use 2015-2024 and show absolute change beside CAGR.

## Data findings beyond the guide
- The dataset's "Share of generation (%)" for Demand and Net imports is relative to total generation (Demand can exceed 100%, Net imports can be negative). Share-range checks apply to the generation mix only.
- A few tiny systems (< 0.1 TWh) show shares slightly above 100 because of rounding.
- Germany's series jumps from 38.6 TWh (1989) to 542 TWh (1990): a series break; do not compute growth across it.

## Statistics
Pearson and Spearman correlations with scatter plots; Mann-Whitney U (rank-biserial effect size) for OECD / G20 / Africa vs the rest; Kruskal-Wallis across continents (epsilon-squared). Sample sizes are always reported. Correlation is not causation: renewable share and emissions intensity are linked by construction.

## Energy Transition Performance Index
Indicators: renewable share 2024 (higher better), 5-year change in renewable share in percentage points (higher better), fossil share (lower better), emissions intensity (lower better). Capped at the 5th/95th percentile, min-max scaled to 0-100, flipped where lower is better, equal weights (25% each). Included: countries with >= 1 TWh and complete indicators; excluded countries are listed. Sensitivity: four weight schemes, a 10-year window, and minimum sizes of 5 and 10 TWh; ranks are compared on the common country set (Spearman correlation, top-10 overlap, biggest movers).

## Forecasting
Series: World and USA, China, India, Germany, Brazil (total generation, demand, renewables), 2000-2024. Train 2000-2019, test 2020-2024 (includes COVID-19). Models: naive last value, naive drift, linear trend, damped-trend exponential smoothing (ETS), ARIMA(1,1,1) with drift. Metrics: MAE and MAPE; a model must beat the better naive baseline. The best model by held-out MAE is re-trained to 2024 and projected 10 years with 95% intervals. Forecasts continue past trends; they are not predictions.

## Interactive world maps (`src/maps.py`)
- Countries only, matched on ISO 3 code; region/group rows are never mapped. Years 2000-2024 (before 2000 many countries are missing; 2025 is provisional).
- Missing values are grey, never zero. Colour ranges are fixed across years. Generation and emissions use a log10 colour scale (zero is floored at 0.1 so that it can be drawn); hover text always shows the real value.
- Shares and emissions intensity use a fixed 0-100 range or a range capped at the 98th percentile so that a few extreme countries do not wash out the rest.
- The change map compares 2015 and 2024 renewable share for countries with at least 1 TWh in both years; colours are capped at the 98th percentile of absolute change (maximum 40 pp).
- The explorer page embeds the data as compact JSON and draws with Plotly.js (no server needed); per-indicator maps are built with Plotly's animation frames.
- Kosovo is stored under the unofficial code `XKX`. Open the map and check whether Kosovo is coloured; if Plotly does not draw it, say so in the report (the value is still in the tables). Very small islands may be too small to see.

## Advanced analytics (`src/advanced.py`, Phases 14-19)
All methods use countries only, years to 2024, missing values kept missing, and never add individual sources to totals.
- **Segmentation.** K-means on seven standardised mix shares (solar+wind, hydro, other renewables, nuclear, coal, gas, oil and other fossil) plus log10 emissions intensity, for countries with at least 1 TWh in 2024. k (3 to 8) is chosen by silhouette score; cluster ids are renumbered by size; seed fixed (`RANDOM_SEED`). Names come from the largest centroid share (35% or more, otherwise "Mixed"). Clusters describe; they do not rank.
- **Emissions decomposition (additive LMDI-I).** E = G x (F/G) x (E/F) with G total generation, F fossil generation, E emissions. Effects (activity, fossil share, carbon intensity of fossil generation) add up exactly to the change in E. Countries with a zero or missing input in either year are dropped. The World figure sums country effects on the balanced panel; this is valid because countries do not overlap.
- **Convergence.** Sigma: standard deviation of renewable share across the balanced panel by year. Beta: annual change (pp/year) regressed on the starting level, 2000 to 2024, HC3 robust errors, countries with at least 1 TWh at the start. A negative slope means catch-up; it is not causal.
- **Diversification.** Herfindahl-Hirschman index (sum of squared shares of the nine individual sources), effective number of sources (1/HHI) and normalised Shannon entropy.
- **Structural change.** One break per country in a linear trend (least squares on every admissible split, at least 5 years each side), F-test against a single line. The break year is searched, so p-values are optimistic: treat results as screening. `strong` also needs a slope change of 0.5 pp/year or more.
- **Coal peak year.** Year of maximum coal generation 2000-2024 for balanced-panel countries with at least 1 TWh at the peak. Peaks at the window edge may be outside it. "Past peak" means at least 5% below the peak.
- **Anomalies.** Year-on-year changes (generation growth, renewable share change, intensity change) for consecutive years and countries with at least 1 TWh. Detector 1: robust z (median/MAD within country) above 4. Detector 2: Isolation Forest (1% contamination). Rows flagged by both are review candidates (series breaks, COVID-19, outages), not errors.
- **Time series.** Augmented Dickey-Fuller tests on World series (levels with trend, first differences).
- **Net import dependence.** Net imports as a percentage of demand (negative = net exporter). Demand and net imports are not generation and are never added to it.
- **ISO 3 validation.** `src/iso3.py` checks every country code against the ISO 3166-1 alpha-3 list; Kosovo's `XKX` is accepted as a documented exception.

## Limits
Changing coverage before 2000; non-independent countries; current membership flags; small-country effects; no population or GDP in the file (per-person figures need Extension A).
