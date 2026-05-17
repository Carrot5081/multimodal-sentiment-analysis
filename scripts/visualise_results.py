"""
Generate the 4 paper figures from result JSON files.

Usage:
    python scripts/visualise_results.py
    python scripts/visualise_results.py --results_dir results --dataset mvsa_single

Outputs (all in results/figures/):
    main_results_table.png
    accuracy_comparison.png
    incongruence_analysis.png
    confusion_matrix_ours_full.png
"""

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ── global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":   "DejaVu Sans",
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":    150,
})

MODEL_ORDER = [
    "baseline_text",
    "baseline_image",
    "baseline_concat",
    "ours_base",
    "ours_full",
]
MODEL_LABELS = {
    "baseline_text":   "BERT-only",
    "baseline_image":  "ViT-only",
    "baseline_concat": "Concat",
    "ours_base":       "Cross-Attn",
    "ours_full":       "Ours (+ IDM)",
}
PALETTE = ["#95a5a6", "#bdc3c7", "#3498db", "#2980b9", "#e74c3c"]
LABEL_NAMES = ["Negative", "Neutral", "Positive"]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_all_results(results_dir: Path, dataset: str) -> dict[str, list[dict]]:
    """Returns {config_name: [result_dict, ...]} filtered by dataset."""
    grouped: dict[str, list[dict]] = {name: [] for name in MODEL_ORDER}
    for fp in results_dir.glob("*.json"):
        try:
            with open(fp) as f:
                r = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        if r.get("dataset") != dataset:
            continue
        name = r.get("config_name")
        if name in grouped:
            grouped[name].append(r)
    return grouped


def _mean_std(values: list[float | None]) -> tuple[float, float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return 0.0, 0.0
    mean = statistics.mean(clean)
    std  = statistics.pstdev(clean) if len(clean) > 1 else 0.0
    return mean, std


def aggregate(grouped: dict[str, list[dict]]) -> dict[str, dict]:
    """For each config, compute mean±std over seeds for every metric."""
    agg: dict[str, dict] = {}
    for name, records in grouped.items():
        agg[name] = {
            "acc":        _mean_std([r.get("test_accuracy")     for r in records]),
            "f1_w":       _mean_std([r.get("test_f1_weighted")  for r in records]),
            "f1_mac":     _mean_std([r.get("test_f1_macro")     for r in records]),
            "incong_acc": _mean_std([r.get("incongruence_subset_accuracy") for r in records]),
            "n_seeds":    len(records),
        }
    return agg


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Main results heatmap table
# ─────────────────────────────────────────────────────────────────────────────

def plot_main_results_table(agg: dict[str, dict], out_path: Path) -> None:
    metrics = [("acc", "Accuracy"), ("f1_w", "F1-Weighted"),
               ("f1_mac", "F1-Macro"), ("incong_acc", "Incong-Acc")]
    models  = [m for m in MODEL_ORDER if agg[m]["n_seeds"] > 0]

    data  = np.array([[agg[m][k][0] for k, _ in metrics] for m in models])
    annot = np.array([
        [f"{agg[m][k][0]:.3f}\n±{agg[m][k][1]:.3f}" for k, _ in metrics]
        for m in models
    ])

    fig, ax = plt.subplots(figsize=(10, 4))
    sns.heatmap(
        data,
        annot=annot, fmt="",
        xticklabels=[label for _, label in metrics],
        yticklabels=[MODEL_LABELS.get(m, m) for m in models],
        cmap="YlGn", vmin=0.5, vmax=1.0,
        linewidths=0.5, linecolor="white",
        ax=ax,
    )
    ax.set_title("Main Results (mean ± std over 3 seeds)", fontsize=13, pad=12)
    ax.tick_params(axis="x", labelsize=11)
    ax.tick_params(axis="y", labelsize=11, rotation=0)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Accuracy vs model complexity (bar chart + error bars)
# ─────────────────────────────────────────────────────────────────────────────

def plot_accuracy_comparison(agg: dict[str, dict], out_path: Path) -> None:
    models = [m for m in MODEL_ORDER if agg[m]["n_seeds"] > 0]
    means  = [agg[m]["acc"][0] for m in models]
    stds   = [agg[m]["acc"][1] for m in models]
    labels = [MODEL_LABELS.get(m, m) for m in models]
    colors = PALETTE[: len(models)]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, means, yerr=stds, color=colors,
                  capsize=6, edgecolor="white", linewidth=1.2, width=0.55)

    for bar, mean, std in zip(bars, means, stds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + std + 0.005,
            f"{mean:.3f}",
            ha="center", va="bottom", fontsize=10, fontweight="bold",
        )

    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Test Accuracy", fontsize=12)
    ax.set_title("Accuracy vs Model Variant (MVSA-Single)", fontsize=13)
    ax.tick_params(axis="x", labelsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Incongruence subset analysis (grouped bar chart)
# ─────────────────────────────────────────────────────────────────────────────

def plot_incongruence_analysis(agg: dict[str, dict], out_path: Path) -> None:
    models = [m for m in MODEL_ORDER if agg[m]["n_seeds"] > 0]
    labels = [MODEL_LABELS.get(m, m) for m in models]

    overall_means = [agg[m]["acc"][0]        for m in models]
    overall_stds  = [agg[m]["acc"][1]        for m in models]
    incong_means  = [agg[m]["incong_acc"][0] for m in models]
    incong_stds   = [agg[m]["incong_acc"][1] for m in models]

    x     = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    b1 = ax.bar(x - width / 2, overall_means, width, yerr=overall_stds,
                label="Overall Accuracy", color="#3498db", capsize=5,
                edgecolor="white", linewidth=1.2)
    b2 = ax.bar(x + width / 2, incong_means,  width, yerr=incong_stds,
                label="Incongruent Subset Acc.", color="#e74c3c", capsize=5,
                edgecolor="white", linewidth=1.2)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Overall vs Incongruent-Subset Accuracy\n"
                 "(shows IDM benefit on hard sarcasm/irony cases)", fontsize=12)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Confusion matrix for ours_full best seed
# ─────────────────────────────────────────────────────────────────────────────

def plot_confusion_matrix(grouped: dict[str, list[dict]], out_path: Path) -> None:
    records = grouped.get("ours_full", [])
    if not records:
        print("No ours_full results found; skipping confusion matrix.")
        return

    # pick the seed with the highest test_f1_weighted
    best = max(records, key=lambda r: r.get("test_f1_weighted") or 0.0)
    cm   = best.get("confusion_matrix")
    if cm is None:
        print("No confusion matrix in ours_full result; skipping.")
        return

    cm_arr = np.array(cm)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_arr,
        annot=True, fmt="d",
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        cmap="Blues",
        linewidths=0.5, linecolor="white",
        ax=ax,
    )
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("True",      fontsize=12)
    ax.set_title(
        f"Confusion Matrix — ours_full (seed={best.get('seed', '?')})\n"
        f"F1-W={best.get('test_f1_weighted', 0):.4f}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default=None)
    p.add_argument("--dataset",     default="mvsa_single")
    args = p.parse_args()

    project_root = Path(__file__).resolve().parent.parent
    results_dir  = Path(args.results_dir) if args.results_dir else project_root / "results"
    figures_dir  = results_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    grouped = load_all_results(results_dir, args.dataset)
    total   = sum(len(v) for v in grouped.values())
    if total == 0:
        print(f"No result files found in {results_dir} for dataset '{args.dataset}'.")
        print("Run training experiments first.")
        return

    print(f"Found {total} result files. Generating figures...")
    agg = aggregate(grouped)

    plot_main_results_table(
        agg, figures_dir / "main_results_table.png"
    )
    plot_accuracy_comparison(
        agg, figures_dir / "accuracy_comparison.png"
    )
    plot_incongruence_analysis(
        agg, figures_dir / "incongruence_analysis.png"
    )
    plot_confusion_matrix(
        grouped, figures_dir / "confusion_matrix_ours_full.png"
    )
    print("\nAll figures saved to", figures_dir)


if __name__ == "__main__":
    main()
