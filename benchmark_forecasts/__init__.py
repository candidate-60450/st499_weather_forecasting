"""ECMWF IFS ENS benchmark for the dissertation."""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
IFS_DATASET = "ecmwf-ifs-ens-forecast-15-day-0-25-degree"
IFS_FOLDER = Path("ifs_ens/time_optimized")
BENCHMARK_DIR = ROOT / "benchmark_data" / "dynamical-org"
IFS_ARCHIVE = BENCHMARK_DIR / IFS_FOLDER
