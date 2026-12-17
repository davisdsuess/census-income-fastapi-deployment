"""Remove the stray spaces from the raw census data.

The raw file ``data/census.csv`` has a space after every comma, both in the
header and in the values (e.g. ``" State-gov"``). This script writes a cleaned
copy, ``data/census_clean.csv``, in which every field is stripped. Column names
are kept exactly as they are (including the hyphens).

Run from the project root::

    python -m starter.clean_data
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data" / "census.csv"
CLEAN_PATH = ROOT / "data" / "census_clean.csv"


def clean_census(raw_path: Path = RAW_PATH, clean_path: Path = CLEAN_PATH) -> Path:
    """Strip whitespace around every comma-separated field and save the result."""
    with open(raw_path, encoding="utf-8") as src:
        lines = [
            ",".join(field.strip() for field in line.rstrip("\n").split(","))
            for line in src
            if line.strip()
        ]
    with open(clean_path, "w", encoding="utf-8") as dst:
        dst.write("\n".join(lines) + "\n")
    return clean_path


if __name__ == "__main__":
    out = clean_census()
    print(f"Cleaned data written to {out}")
