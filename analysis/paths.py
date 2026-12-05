"""Locate local scientific inputs and outputs without machine-specific paths."""

import os
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parent.parent
INPUTS = Path(os.environ.get("SERRA_INPUTS", REPOSITORY / "inputs")).expanduser().resolve()
OUTPUTS = Path(os.environ.get("SERRA_OUTPUTS", REPOSITORY / "outputs")).expanduser().resolve()
DAILY = INPUTS / "daily"
DEVELOPMENT = INPUTS / "development_basins.csv"
POPULATION = INPUTS / "evaluation_candidates.csv"
MANIFEST = INPUTS / "evaluation_manifest.csv"
STATION_METADATA = INPUTS / "station_metadata.csv"
WEIGHTED_RESULTS = OUTPUTS / "weighted_matching"
NEURAL_RESULTS = OUTPUTS / "neural"
FIGURE_TABLES = WEIGHTED_RESULTS / "figure_tables"


def required(path):
    """Give an actionable message when a local prerequisite has not been prepared."""
    if not path.exists():
        raise FileNotFoundError(f"{path} is required. See docs/inputs.md and run the preceding stage.")
    return path
