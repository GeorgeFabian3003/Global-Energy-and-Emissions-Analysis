# Data dictionary

File: `release_generation_yearly_global.csv` - 104,169 rows, 24 columns.
One row = one area, in one year, for one electricity source.

| Column | Type | Meaning | Unit | Missing | Can be empty | Warning |
|---|---|---|---|---|---|---|
| Area | object | Country, economy, region or group name | text | 0 (0.0%) | no | Names are not stable labels; join on ISO 3 code. |
| ISO 3 code | object | Three-letter country code | text | 6,266 (6.02%) | yes | Empty for region and group rows. |
| Year | int64 | Calendar year | year | 0 (0.0%) | no | 2025 is incomplete (provisional). |
| Area type | object | 'Country or economy' or 'Region' | text | 0 (0.0%) | no | Never add countries and regions together. |
| Electricity source | object | Source or aggregate category (17 values) | text | 0 (0.0%) | no | Individual sources and totals share one column: do not double count. |
| Is aggregated source | bool | True for totals built from other sources | bool | 0 (0.0%) | no | Net imports is marked False but is not a generation source. |
| Generation (TWh) | float64 | Electricity generated (Demand and Net imports rows: TWh too) | TWh | 0 (0.0%) | no | Net imports can be negative (net exporter): valid. |
| Generation YoY change (TWh) | float64 | Year-on-year change in generation | TWh | 3,745 (3.6%) | yes | Empty for the first year of a series. |
| Generation YoY change (%) | float64 | Year-on-year change in generation | % | 36,253 (34.8%) | yes | Huge percentages on tiny bases are not meaningful. |
| Share of generation (%) | float64 | Share of total generation | % | 0 (0.0%) | no | Checks should stay within 0-100. |
| Share of generation YoY change (% points) | float64 | Change in share vs previous year | % points | 3,745 (3.6%) | yes |  |
| Capacity (GW) | float64 | Installed capacity | GW | 28,282 (27.15%) | yes | Missing for many rows (Demand, Net imports, some countries): missing is not zero. |
| Emissions (MtCO2e) | float64 | Electricity-related emissions | MtCO2e | 6,307 (6.05%) | yes |  |
| Emissions YoY change (MtCO2e) | float64 | Year-on-year change in emissions | MtCO2e | 9,828 (9.43%) | yes |  |
| Emissions YoY change (%) | float64 | Year-on-year change in emissions | % | 48,380 (46.44%) | yes |  |
| Share of emissions (%) | float64 | Share of total electricity emissions | % | 6,307 (6.05%) | yes |  |
| Emissions intensity (gCO2e/kWh) | float64 | Emissions per kWh generated | gCO2e/kWh | 39,746 (38.16%) | yes | Missing where generation is zero or emissions unknown. |
| Continent | object | Continent label of the country | text | 6,266 (6.02%) | yes | Empty for region/group rows; no separate Latin America label. |
| Ember region | object | Ember's regional grouping | text | 6,266 (6.02%) | yes | Empty for region/group rows. |
| EU member | bool | Current EU membership flag | bool | 0 (0.0%) | no | Constant over time: not historical. |
| OECD member | bool | Current OECD membership flag | bool | 0 (0.0%) | no | Constant over time: not historical. |
| G20 member | bool | Current G20 membership flag | bool | 0 (0.0%) | no | Constant over time: not historical. |
| G7 member | bool | Current G7 membership flag | bool | 0 (0.0%) | no | Constant over time: not historical. |
| ASEAN member | bool | Current ASEAN membership flag | bool | 0 (0.0%) | no | Constant over time: not historical. |

## Row and source types

- Individual sources: Solar, Wind, Hydro, Bioenergy, Other renewables, Nuclear, Coal, Gas, Other fossil.
- Totals (sums of the above): Wind and solar, Hydro, bioenergy and other renewables, Renewables, Clean, Fossil, Total generation.
- Other (not generation sources): Demand, Net imports.
- `Share of generation (%)` for Demand and Net imports is relative to total generation: Demand can exceed 100% and Net imports can be negative.
- Countries vs groups: `Area type` = 'Country or economy' or 'Region'. Groups overlap; never add them.
