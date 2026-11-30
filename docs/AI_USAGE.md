# AI-use and quality-control log (Extension D)

Fill in one row per use of an AI tool. Include at least one case where the tool was wrong and you caught it.

| Date | Task | What I asked | What it produced | How I checked it | Result |
|---|---|---|---|---|---|
| | Code scaffold for the pipeline | Python modules for cleaning, checks, tables, analysis, plots | Repository in `src/` | pytest (35 tests); World/Africa 2024 values compared with the project guide; shares compared with the dataset's share column | Passed |
| | Share-range check | Test that shares lie in 0-100 | First version flagged 4,047 rows | Inspected rows: Demand/Net imports shares are relative to generation; tiny-base rounding | Check redefined for the generation mix only |
| | Fossil-peak table | Countries with the biggest fall since peak | Listed countries with peaks below 0.3 TWh | Looked at peak values | Added a minimum-peak rule (1 TWh) |
| | Advanced analytics module | Clustering, LMDI decomposition, convergence, breaks, anomalies | `src/advanced.py` plus 27 tests | Hand-checkable synthetic cases (effects must add up exactly; known break year; injected spike); World totals compared with the pipeline | Passed |
| | Map layers | Clusters, dominant source, coal peak, change maps | `src/maps_advanced.py` | Rendered every map in headless Chrome and looked at it | Found: animated maps auto-played to the wrong year; slider overlapped the source note; map was centred on the Pacific. All fixed |
| | README figures | Summary of findings | Draft said Africa has 51 countries | Counted rows in `africa_country_profile_2024.csv` | Wrong: 49 countries with 2024 data. Corrected |
| | Hover text | Build strings with pandas string concatenation | Crashed with newer pandas string dtype | Ran the pipeline | Rewritten with plain Python strings |
| | | | | | |
