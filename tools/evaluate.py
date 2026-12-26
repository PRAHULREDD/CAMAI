"""Compare measured speeds with true speeds.

python tools/evaluate.py REPORT.csv truth.csv

REPORT.csv  "Download speeds (CSV)" button in the app, saved in Downloads
truth.csv   you write it, two columns: vehicle,true_kmh
"""
import csv
import sys
from pathlib import Path


def errors(measured, truth):
    """Both map vehicle -> km/h. Returns (count, missed, mean km/h, mean %)."""
    both = [v for v in truth if v in measured]
    if not both:
        return 0, len(truth), None, None
    diff = [abs(measured[v] - truth[v]) for v in both]
    share = [d / truth[v] * 100 for d, v in zip(diff, both)]
    return len(both), len(truth) - len(both), sum(diff) / len(diff), sum(share) / len(share)


def read(path, column):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {row["vehicle"]: float(row[column]) for row in csv.DictReader(f)}


if __name__ == "__main__":
    files = sys.argv[1:]
    if len(files) != 2 or not all(Path(f).exists() for f in files):
        missing = [f for f in files if not Path(f).exists()]
        sys.exit(__doc__ + (f"\nNot found: {', '.join(missing)}" if missing else ""))
    n, missed, kmh, percent = errors(read(sys.argv[1], "kmh"), read(sys.argv[2], "true_kmh"))
    if not n:
        sys.exit("No vehicle numbers in common.")
    print(f"{n} vehicles compared, {missed} not measured")
    print(f"mean error {kmh:.1f} km/h ({percent:.1f}%)")
