"""One command: raw CSV -> cleaned layer -> checks -> analytical tables -> analysis -> figures -> reports.

    python run_pipeline.py                 # everything
    python run_pipeline.py --skip-figures  # faster
    python run_pipeline.py --skip-maps     # no HTML maps

Replace data/raw/release_generation_yearly_global.csv with a new release and run again to update.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src import advanced as AD  # noqa: E402
from src import analysis as A  # noqa: E402
from src import checks as K  # noqa: E402
from src import config as C  # noqa: E402
from src import dashboard as DB  # noqa: E402
from src import maps as M  # noqa: E402
from src import plots as P  # noqa: E402
from src import reporting as R  # noqa: E402
from src import tables as T  # noqa: E402
from src.cleaning import load_raw, run_cleaning  # noqa: E402


def main(skip_figures: bool = False, skip_maps: bool = False) -> dict:
    t0 = time.time()
    C.ensure_dirs()
    out = {}

    def say(msg):
        print(f"[{time.time() - t0:5.1f}s] {msg}")

    say("Phase 1  load raw + data dictionary")
    raw = load_raw()
    R.write_data_dictionary(raw, C.DOCS_DIR / "data_dictionary.md")

    say("Phase 3  cleaning (raw -> cleaned layer)")
    df, log = run_cleaning(raw)
    out["cleaned"], out["log"] = df, log

    say("Phase 2  quality checks")
    results = K.run_all_checks(df)
    K.write_quality_report(df, results, C.DOCS_DIR / "data_quality_report.md")
    results.to_csv(C.REPORT_DIR / "quality_checks.csv", index=False)
    K.country_vs_world(df).to_csv(C.REPORT_DIR / "countries_vs_world.csv")
    K.coverage_by_year(df).to_csv(C.REPORT_DIR / "coverage_by_year.csv")
    out["checks"] = results
    failed = results[~results["passed"]]
    say(f"         {len(results) - len(failed)}/{len(results)} checks passed" + (f"; review: {', '.join(failed['name'])}" if len(failed) else ""))

    say("Phase 4  analytical tables")
    cy = T.build_country_year(df)
    gy = T.build_group_year(df)
    bp = T.build_balanced_panel(cy)
    snap = T.build_snapshot(cy)
    labels = T.country_labels(df)
    T.save_tables({"country_year": cy, "group_year": gy, "balanced_panel_2000_2024": bp,
                   "snapshot_2024": snap, "country_labels": labels})
    share_check = A.verify_shares(df, cy)
    share_check.to_csv(C.REPORT_DIR / "share_verification.csv", index=False)
    out.update(cy=cy, gy=gy, bp=bp, snap=snap)

    say("Phase 5-6  rankings, groups, Africa, G7")
    ranks = A.rankings(snap, cy)
    for name, t in ranks.items():
        t.to_csv(C.REPORT_DIR / f"ranking_{name}.csv", index=False)
    gc = A.group_comparison(snap)
    gc.to_csv(C.REPORT_DIR / "group_comparison_2024.csv", index=False)
    tiers = A.classify_quartiles(snap)
    tiers.to_csv(C.REPORT_DIR / "tiers_renewable_share.csv", index=False)
    (C.REPORT_DIR / "tiers_rule.txt").write_text(tiers.attrs["rule"] + "\n")
    A.africa_inside(snap).to_csv(C.REPORT_DIR / "africa_country_profile_2024.csv", index=False)
    A.g7_story(cy).to_csv(C.REPORT_DIR / "g7_story.csv", index=False)
    A.solar_wind_added(cy).to_csv(C.REPORT_DIR / "solar_wind_added_2015_2024.csv", index=False)
    A.capacity_coverage(cy).to_csv(C.REPORT_DIR / "capacity_coverage_2024.csv", index=False)
    A.peak_years(bp, "fossil").sort_values("fall_from_peak_pct").to_csv(C.REPORT_DIR / "fossil_peak_and_fall.csv", index=False)
    A.takeoff_year(bp, "solar_share", 1.0).to_csv(C.REPORT_DIR / "solar_takeoff_year.csv", index=False)
    out.update(ranks=ranks, group_comparison=gc)

    say("Phase 7  statistics")
    corr = A.correlation_table(snap)
    tests = A.group_tests(snap)
    kw = pd.DataFrame([A.kruskal(snap)])
    corr.to_csv(C.REPORT_DIR / "correlations.csv", index=False)
    tests.to_csv(C.REPORT_DIR / "group_tests_mann_whitney.csv", index=False)
    kw.to_csv(C.REPORT_DIR / "kruskal_regions.csv", index=False)
    out.update(corr=corr, tests=tests, kruskal=kw)

    say("Phase 8  Energy Transition Performance Index")
    inputs, excluded = A.etpi_inputs(cy)
    etpi = A.etpi_score(inputs)
    sens, movers = A.etpi_sensitivity(cy)
    etpi.to_csv(C.ANALYTICAL_DIR / "etpi_ranking.csv", index=False)
    excluded.to_csv(C.REPORT_DIR / "etpi_excluded_countries.csv")
    sens.to_csv(C.REPORT_DIR / "etpi_sensitivity.csv", index=False)
    movers.to_csv(C.REPORT_DIR / "etpi_rank_movers.csv", index=False)
    out.update(etpi=etpi, etpi_sensitivity=sens)

    say("Phase 9  forecasting (trained to 2024 only)")
    acc, fc = A.run_forecasts(cy, gy)
    acc.to_csv(C.REPORT_DIR / "forecast_accuracy.csv", index=False)
    fc.to_csv(C.REPORT_DIR / "forecasts.csv", index=False)
    out.update(forecast_accuracy=acc, forecasts=fc)

    say("Phase 14-19 advanced analytics (clusters, decomposition, convergence, breaks, anomalies)")
    adv = AD.run_advanced(cy, gy, snap)
    for name, t in adv.items():
        if name == "country_year_enriched":
            continue
        t.to_csv(C.REPORT_DIR / f"advanced_{name}.csv", index=False)
    cye = adv["country_year_enriched"]
    cye.to_csv(C.ANALYTICAL_DIR / "country_year_enriched.csv", index=False)
    out["advanced"] = adv
    say(f"         {adv['clusters']['cluster'].nunique()} clusters; {int((adv['anomalies']['n_flags'] == 2).sum())} anomalies flagged by both detectors")

    if not skip_figures:
        say("Phase 10 figures")
        out["figures"] = P.make_all_figures(df, cy, gy, snap, etpi, fc, acc)

    if not skip_maps:
        say("Phase 10b interactive world maps (HTML)")
        out["maps"] = M.make_all_maps(cye, etpi, adv)
        say(f"         {len(out['maps'])} map files in docs/maps/ (open index.html)")

    say("Phase 11b dashboard + landing page (docs/)")
    DB.write_dashboard(df, cy, gy, snap, etpi, fc, acc, adv, gc)
    DB.write_landing(has_maps=not skip_maps)
    (C.DOCS_DIR / ".nojekyll").write_text("")

    say("Phase 11 Power BI exports")
    cy.to_csv(C.POWERBI_DIR / "country_year.csv", index=False)
    gy.to_csv(C.POWERBI_DIR / "group_year.csv", index=False)
    etpi.to_csv(C.POWERBI_DIR / "etpi.csv", index=False)
    adv["clusters"].to_csv(C.POWERBI_DIR / "clusters.csv", index=False)
    cye.to_csv(C.POWERBI_DIR / "country_year_enriched.csv", index=False)

    say("Phase 13 key figures + executive summary draft")
    kf = R.key_figures(gy, cy, snap, df)
    kf.to_csv(C.REPORT_DIR / "key_figures.csv", index=False)
    (C.REPORT_DIR / "executive_summary_DRAFT.md").write_text(
        R.executive_summary_draft(kf, ranks, etpi, tests, corr, acc), encoding="utf-8")
    out["key_figures"] = kf
    say("done")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-figures", action="store_true", help="skip the static PNG charts")
    ap.add_argument("--skip-maps", action="store_true", help="skip the interactive HTML maps")
    a = ap.parse_args()
    main(a.skip_figures, a.skip_maps)
