"""Small helpers so every notebook starts the same way in Google Colab, locally and on GitHub."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def find_root(start: Path | None = None) -> Path:
    """Folder that contains src/ and run_pipeline.py (works from notebooks/ or the repo root)."""
    p = (start or Path.cwd()).resolve()
    for cand in [p, *p.parents]:
        if (cand / "src" / "config.py").exists():
            return cand
    raise FileNotFoundError("Could not find the project root (folder with src/config.py). "
                            "In Colab: clone the repo or run notebooks/00_run_full_pipeline.ipynb first.")


def setup() -> Path:
    """Put the project on the import path and make it the working folder."""
    root = find_root()
    os.environ.setdefault("GEA_ROOT", str(root))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.chdir(root)
    return root


def load_all(rebuild_if_missing: bool = True):
    """Return (cleaned, country_year, group_year, snapshot_2024). Runs the pipeline once if needed."""
    from . import config as C
    from . import tables as T
    from .cleaning import load_cleaned
    if rebuild_if_missing and not (C.CLEANED_PATH.exists() or C.CLEANED_PATH.with_suffix(".csv").exists()):
        import run_pipeline
        run_pipeline.main(skip_figures=True, skip_maps=True)
    df = load_cleaned()
    cy = T.build_country_year(df)
    return df, cy, T.build_group_year(df), T.build_snapshot(cy)


def show_figure(path):
    """Display a saved PNG inline."""
    from IPython.display import Image, display
    display(Image(str(path)))
