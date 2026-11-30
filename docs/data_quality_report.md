# Data quality report

Rows: 104,169. Columns: 30. Checks run: 15.

## What is fine

- **no_duplicates**: 0 duplicate area-year-source rows
- **valid_iso_codes**: missing=0, wrong length=0, codes with >1 name=0, names with >1 code=0
- **regions_have_no_iso_code**: 0 region rows carry an ISO code
- **fossil_plus_clean_equals_total**: 0 of 5910 country-years differ by more than 0.05 TWh (max gap 0.001 TWh)
- **renewables_plus_nuclear_equals_clean**: 0 of 5453 country-years differ by more than 0.05 TWh (max gap 0.001 TWh)
- **solar_plus_wind_equals_wind_and_solar**: 0 of 5637 country-years differ by more than 0.05 TWh (max gap 0.001 TWh)
- **demand_equals_generation_plus_imports**: 0 of 5556 country-years differ by more than 0.05 TWh (max gap 0.001)
- **countries_sum_close_to_world**: accepted gap 1.0%; years above: 0; max gap 0.36% (2024: -0.36%)
- **shares_between_0_and_100**: 0 mix-share values outside 0-100.5; 223 values of 100.01-100.5 are rounding on tiny bases. Demand/Net imports shares excluded (relative to generation).
- **no_negative_generation**: 0 negative generation rows (Net imports excluded: negatives there are valid)
- **intensity_plausible**: 0 total-generation intensities outside 0-1500 gCO2e/kWh (max 1307)
- **no_sudden_drop_to_zero**: 0 country-years where generation drops from >1 TWh to 0
- **coverage_flagged**: 16 years have fewer than 100 countries with total generation: 1985-1999 and 2025. 2024: 194 countries, 2025: 95 (provisional). Use balanced samples for long trends.
- **membership_flags_constant_over_time**: flags never change within a country => they are CURRENT membership, not historical

## What is flawed or needs care

- **no_extreme_jumps**: 1 country-years with total generation change above 200% (base >= 10 TWh): Germany 1990. Probable series break (e.g. German reunification 1990): do not use as a growth rate.

Missing values (counts and share of all rows):

- `emissions_yoy_change`: 48,380 (46.44%)
- `emissions_intensity_gco2e_kwh`: 39,746 (38.16%)
- `generation_yoy_change`: 36,253 (34.8%)
- `capacity_gw`: 28,282 (27.15%)
- `emissions_yoy_change_mtco2e`: 9,828 (9.43%)
- `emissions_mtco2e`: 6,307 (6.05%)
- `share_of_emissions`: 6,307 (6.05%)
- `iso_3_code`: 6,266 (6.02%)
- `continent`: 6,266 (6.02%)
- `ember_region`: 6,266 (6.02%)
- `share_of_generation_yoy_change_points`: 3,745 (3.6%)
- `generation_yoy_change_twh`: 3,745 (3.6%)

## What we will do about it

- Keep missing values as missing; never fill with zero. Always report how many countries a capacity figure covers.
- Keep negative Net imports (net exporters).
- Use countries only for totals and rankings; never add overlapping groups.
- Treat 2025 as provisional: excluded from rankings, growth and forecasts.
- Use the balanced sample (countries present every year 2000-2024) for long trends.
- Membership flags are current membership; a year-aware OECD flag (`oecd_member_in_year`) is built from join years.
- Accepted gap between the sum of countries and the World row: 1% (2000-2024).
