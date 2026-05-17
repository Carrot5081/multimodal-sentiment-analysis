"""
Read all result JSON files in results/ and print a formatted summary table.

Usage:
    python scripts/summarise_results.py                        # all configs
    python scripts/summarise_results.py --config configs/ours_full.yaml
    python scripts/summarise_results.py --config_name ours_full
"""

import argparse
import json
from pathlib import Path


METRICS = [
    ("test_accuracy",               "Acc"),
    ("test_f1_weighted",            "F1-W"),
    ("test_f1_macro",               "F1-Mac"),
    ("incongruence_subset_accuracy","Incong-Acc"),
]

COL_W = 10   # column width


def load_results(results_dir: Path, config_name: str | None) -> list[dict]:
    pattern = f"{config_name}_seed*_*.json" if config_name else "*.json"
    files   = sorted(results_dir.glob(pattern))
    records = []
    for fp in files:
        try:
            with open(fp) as f:
                records.append(json.load(f))
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [warn] Skipping {fp.name}: {e}")
    return records


def fmt(v: float | None) -> str:
    return f"{v:.4f}" if v is not None else "  N/A  "


def print_table(records: list[dict], config_name: str) -> None:
    # group by dataset
    datasets = sorted({r.get("dataset", "unknown") for r in records})
    for dataset in datasets:
        rows = [r for r in records if r.get("dataset") == dataset]
        if not rows:
            continue

        print(f"\nConfig: {config_name} | Dataset: {dataset}")
        header = f"{'Seed':<8}" + "".join(f"{m[1]:>{COL_W}}" for m in METRICS)
        print(header)
        print("─" * len(header))

        metric_vals: dict[str, list[float]] = {m[0]: [] for m in METRICS}

        for row in sorted(rows, key=lambda r: r.get("seed", 0)):
            line = f"{row.get('seed', '?'):<8}"
            for key, _ in METRICS:
                v = row.get(key)
                line += f"{fmt(v):>{COL_W}}"
                if v is not None:
                    metric_vals[key].append(v)
            print(line)

        print("─" * len(header))

        # mean / std row
        import statistics
        mean_line = f"{'Mean':<8}"
        std_line  = f"{'Std':<8}"
        for key, _ in METRICS:
            vals = metric_vals[key]
            if vals:
                mean_line += f"{fmt(statistics.mean(vals)):>{COL_W}}"
                std_line  += f"{fmt(statistics.pstdev(vals)):>{COL_W}}"
            else:
                mean_line += f"{'N/A':>{COL_W}}"
                std_line  += f"{'N/A':>{COL_W}}"
        print(mean_line)
        print(std_line)


def main() -> None:
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--config",      help="Path to a YAML config (extracts name)")
    g.add_argument("--config_name", help="Config name string (e.g. ours_full)")
    p.add_argument(
        "--results_dir",
        default=None,
        help="Path to results directory (default: <repo_root>/results)",
    )
    args = p.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    results_dir  = Path(args.results_dir) if args.results_dir else project_root / "results"

    if args.config:
        config_name: str | None = Path(args.config).stem
    elif args.config_name:
        config_name = args.config_name
    else:
        config_name = None

    records = load_results(results_dir, config_name)
    if not records:
        print(f"No result files found in {results_dir}" +
              (f" matching '{config_name}'" if config_name else "") + ".")
        return

    if config_name:
        print_table(records, config_name)
    else:
        # group by config_name and print each
        names = sorted({r.get("config_name", "unknown") for r in records})
        for name in names:
            group = [r for r in records if r.get("config_name") == name]
            print_table(group, name)


if __name__ == "__main__":
    main()
