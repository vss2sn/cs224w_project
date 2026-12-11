"""Rebuild the article's hour-12, top-1% comparison from bundled per-run counts."""

import json
from pathlib import Path
from statistics import mean


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    report = json.loads((root / "report/depth2/september-subgroup.json").read_text())
    cohort = report["checks"]
    slots = cohort["k_01"]
    positives = cohort["n_positive"]
    methods = [
        ("G_mlp2", "G2 (graph + count and mean)"),
        ("H_mlp2", "H2 (count and mean)"),
        ("newest", "Newest-first"),
    ]
    print(f"September, hour 12: {slots:,} slots (1% of {cohort['n_pool']:,} notes), "
          f"{positives:,} snapshot-Helpful notes.")
    print()
    print("| Ranking | Runs | Expected Helpful | Recall@1% |")
    print("| --- | ---: | ---: | ---: |")
    for key, label in methods:
        runs = report["methods"][key]["attribution"]
        # Each run already allocates boundary ties in expectation. Average before rounding.
        captures = mean(run["0.01"]["positives_expected"] for run in runs.values())
        print(f"| {label} | {len(runs)} | {captures:.1f} | {captures / positives:.2%} |")


if __name__ == "__main__":
    main()
