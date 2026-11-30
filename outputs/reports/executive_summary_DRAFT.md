# Executive summary (DRAFT - review and rewrite in your own words)

**Question.** How has the world's electricity mix, renewable energy and carbon intensity changed, and how do countries,
regions and groups compare?

**Data.** Global yearly electricity data, 1985-2024 (2025 is provisional and excluded). Countries and groups are
never mixed in totals; membership flags are current membership.

**Key findings (all numbers come from code, see `key_figures.csv`).**

1. World electricity generation rose from 15,325 TWh in 2000 to 31,121 TWh in 2024.
2. Renewables supplied 31.8% of generation in 2024 (up from 18.7% in 2000); solar and wind together about 15.1%. Fossil fuels still supplied 59.3%.
3. Coal produced 34.2% of electricity but 65% of the 14,702 MtCO2e emitted. Coal is the largest source of emissions. World grid intensity was 472 gCO2e/kWh.
4. Rankings depend on the measure: 8 countries of at least 1 TWh run on (almost) 100% renewables, mostly small hydro-rich systems, while China generates the most renewable electricity in absolute terms.
5. Across countries, renewable share and emissions intensity are strongly negatively related (Spearman -0.88, n=159); this is expected by construction and is not a causal claim. OECD members have a higher median renewable share than other economies (a statistically detectable difference; effect size 0.33, n=38 vs 121; current membership).
6. Africa generated 975 TWh in 2024 with 25.8% renewables, but its 51 countries differ greatly; Africa is not one market.

**Index and forecasts.** The Energy Transition Performance Index ranks 159 countries; Venezuela is first with equal weights (rankings shift with weights: see the sensitivity table).
For the world series the best model (`arima_111_drift`, held-out MAPE 1.8%) beat the naive baseline; forecasts are a continuation of past trends, not predictions. The 2020-2024 test window includes the COVID-19 shock.

**Limits.** Changing country coverage before 2000, current (not historical) membership flags, small-country effects, no population data in the file, countries are not independent observations.
