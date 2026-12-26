"""Paths and constants shared by all phases."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "combined_df.csv"
PROCESSED = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"

SOURCE_COMMIT = "0757fcdad84102b3ef124eed633c94ffea855367"
SOURCE_URL = (
    "https://raw.githubusercontent.com/Harsh502s/Autonomous-Text-Tagging-System/"
    f"{SOURCE_COMMIT}/Data/combined_df.csv"
)
SOURCE_SHA256 = "ed701ede93012b637310d97166e1ab7ae77418a528074f38836dd7cee8a0d8ae"

SEED = 42
MAX_TAGS = 5  # Stack Exchange limit
MIN_TRAIN = 80  # training examples a tag needs to be predicted
