"""Dry-run test for oversample.plan_oversample.

Prints the weight report and the list of extra image file names that
would be created, without touching any files.
Optionally saves a distribution subplot figure.

Usage
-----
    uv run python tests/test_oversample_dryrun.py
    uv run python tests/test_oversample_dryrun.py <data.yaml> [--seed N] [--plot PATH]

Positional argument (optional):
    data_yaml    path to dataset yaml  (default: data/coco.yaml)

Options:
    --seed N     random seed for reproducibility (default: 42)
    --plot PATH  save distribution figure to PATH (default: tests/oversample_dist.png)
                 pass --no-plot to skip saving
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from oversample import plan_oversample

_DEFAULT_PLOT = str(Path(__file__).parent / "oversample_dist.png")


def _parse_args() -> tuple[str, int, str | None]:
    parser = argparse.ArgumentParser(description="Oversample dry-run")
    parser.add_argument(
        "data_yaml",
        nargs="?",
        default="data/coco.yaml",
        help="Path to dataset yaml (default: data/coco.yaml)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    plot_group = parser.add_mutually_exclusive_group()
    plot_group.add_argument(
        "--plot",
        metavar="PATH",
        default=_DEFAULT_PLOT,
        help=f"Save distribution figure to PATH (default: {_DEFAULT_PLOT})",
    )
    plot_group.add_argument(
        "--no-plot",
        dest="plot",
        action="store_const",
        const=None,
        help="Skip saving the figure",
    )
    args = parser.parse_args()
    return args.data_yaml, args.seed, args.plot


def main() -> None:
    yaml_path, seed, plot_path = _parse_args()

    print(f"dataset yaml : {yaml_path}")
    print(f"seed         : {seed}")
    print(f"plot         : {plot_path or '(skipped)'}")
    print()

    added_names, report = plan_oversample(yaml_path, seed=seed, plot_path=plot_path)

    print(report)

    if not added_names:
        print("\n(no extra images would be added)")
    else:
        print(f"\nextra image file names ({len(added_names)} total):")

    if plot_path:
        print(f"\nfigure saved → {plot_path}")


if __name__ == "__main__":
    main()
