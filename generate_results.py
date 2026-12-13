"""Export the IFS benchmark and simulation results to results/Figures."""

import argparse
from pathlib import Path

from benchmark_forecasts import IFS_ARCHIVE, ROOT
from benchmark_forecasts.ifs_results import generate_results
from config import OUTPUT
from simulation_results import generate_simulation_results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=OUTPUT)
    parser.add_argument("--archive", type=Path, default=IFS_ARCHIVE)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "Figures")
    args = parser.parse_args(argv)
    generate_results(args.experiment, args.archive, args.output_dir)
    generate_simulation_results(args.experiment, args.output_dir)


if __name__ == "__main__":
    main()
