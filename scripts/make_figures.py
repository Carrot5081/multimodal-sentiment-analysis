"""
Generate 5 presentation figures from experiment results and training logs.

Figures produced in results/figures/:
  fig1_model_comparison.png      — bar chart: all models, F1-W + error bars
  fig2_iteration_progress.png    — line chart: v1→v5 improvement story
  fig3_incongruence_analysis.png — grouped bar: overall vs incongruent subset
  fig4_confusion_matrix.png      — heatmap: best model (ours_full_clip seed2222)
  fig5_training_curves.png       — loss + val_F1 curves across key models

Usage (run from project root):
    python scripts/make_figures.py
"""

import json
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import seaborn as sns

# ── global style ───────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":        "DejaVu Sans",
    "font.size":          12,
    "axes.titlesize":     14,
    "axes.labelsize":     12,
    "xtick.labelsize":    11,
    "ytick.labelsize":    11,
    "legend.fontsize":    11,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         150,
})

ROOT    = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
LOGS    = RESULTS / "logs"
FIGS    = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

LABEL_NAMES = ["Negative", "Neutral", "Positive"]


# ─────────────────────────────────────────────────────────────────────────────
# Data helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_jsons(directory: Path, pattern: str = "*.json") -> list[dict]:
    out = []
    for fp in sorted(directory.glob(pattern)):
        try:
            out.append(json.loads(fp.read_text()))
        except Exception:
            pass
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    clean = [v for v in values if v is not None]
    if not clean:
        return 0.0, 0.0
    return statistics.mean(clean), (statistics.pstdev(clean) if len(clean) > 1 else 0.0)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1 — Model comparison bar chart
# ─────────────────────────────────────────────────────────────────────────────

def fig1_model_comparison():
    # ordered from simple → complex
    models = [
        ("baseline_image",   "ViT-only\n(Baseline)",     RESULTS),
        ("baseline_text",    "BERT-only\n(Baseline)",    RESULTS),
        ("baseline_concat",  "Concat\n(Baseline)",       RESULTS),
        ("ours_base",        "Cross-Attn\nBERT+ViT",     RESULTS),
        ("ours_full",        "Ours+IDM\nBERT+ViT",       RESULTS),
        ("ours_base_clip",   "Cross-Attn\nCLIP",         RESULTS),
        ("ours_full_clip",   "Ours+IDM\nCLIP (Best)",    RESULTS),
    ]

    means, stds, labels, colors = [], [], [], []
    palette = ["#bdc3c7", "#95a5a6", "#7f8c8d",
               "#3498db", "#2980b9", "#e67e22", "#e74c3c"]

    for cfg_name, label, src_dir in models:
        recs = load_jsons(src_dir, f"{cfg_name}_seed*_mvsa_single.json")
        vals = [r.get("test_f1_weighted") for r in recs if r.get("test_f1_weighted")]
        m, s = mean_std(vals)
        means.append(m * 100)
        stds.append(s * 100)
        labels.append(label)

    colors = palette[: len(means)]
    x = np.arange(len(labels))

    fig, ax = plt.subplots(figsize=(13, 6))
    bars = ax.bar(x, means, yerr=stds, color=colors, capsize=6,
                  edgecolor="white", linewidth=1.2, width=0.6, zorder=3)

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + s + 0.5,
                f"{m:.1f}%", ha="center", va="bottom",
                fontsize=10, fontweight="bold")

    ax.axhline(means[1], color="#95a5a6", linestyle="--",
               linewidth=1.2, alpha=0.7, label=f"BERT-only baseline ({means[1]:.1f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Test F1-Weighted (%)")
    ax.set_ylim(0, 90)
    ax.set_title("Model Comparison — MVSA-Single\n(mean ± std over 3 seeds)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    fig.tight_layout()

    out = FIGS / "fig1_model_comparison.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2 — Iteration improvement line chart
# ─────────────────────────────────────────────────────────────────────────────

def fig2_iteration_progress():
    # Load from archived version directories
    versions = [
        ("v1\nOriginal\n(BERT+ViT,\npatience=3)",
         RESULTS / "v1_original", "ours_full_seed*_mvsa_single.json", False),

        ("v2\nHyperparam\nTuning\n(BERT+ViT)",
         RESULTS / "v2_improved", "ours_full_seed*_mvsa_single.json", False),

        ("v3\nCLIP\n(Wrong\nTokenizer)",
         RESULTS / "v3_clip_wrong_tokenizer", "ours_full_clip_seed*_mvsa_single.json", True),

        ("v4\nCLIP\n(Fixed\nTokenizer)",
         RESULTS / "v4_clip_fixed", "ours_full_clip_seed*_mvsa_single.json", False),

        ("v5\nCLIP\n(Over-tuned\nLR)",
         RESULTS / "v5_clip_overtuned", "ours_full_clip_v2_seed*_mvsa_single.json", True),
    ]

    means, stds, x_labels, is_failure = [], [], [], []
    for label, src, pat, fail in versions:
        recs = load_jsons(src, pat)
        vals = [r.get("test_f1_weighted") for r in recs if r.get("test_f1_weighted")]
        m, s = mean_std(vals)
        means.append(m * 100)
        stds.append(s * 100)
        x_labels.append(label)
        is_failure.append(fail)

    x = np.arange(len(means))
    fig, ax = plt.subplots(figsize=(13, 6))

    # draw connecting line
    ax.plot(x, means, color="#2c3e50", linewidth=2, zorder=2)

    # draw points — red for failures, green for improvements
    for i, (m, s, fail) in enumerate(zip(means, stds, is_failure)):
        color = "#e74c3c" if fail else "#27ae60"
        marker = "x" if fail else "o"
        ax.errorbar(i, m, yerr=s, fmt=marker, color=color,
                    markersize=10, capsize=6, linewidth=2, zorder=3)

        offset = -2.8 if fail else 1.2
        ax.annotate(f"{m:.1f}%",
                    xy=(i, m), xytext=(i, m + offset + (s if not fail else -s)),
                    ha="center", fontsize=11, fontweight="bold", color=color)

    # annotation for failures
    ax.annotate("Bug: BERT tokenizer\nfed to CLIP model",
                xy=(2, means[2]), xytext=(2.3, means[2] - 8),
                fontsize=9, color="#e74c3c",
                arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.2))

    ax.annotate("Overcorrection:\nencoder_lr too small",
                xy=(4, means[4]), xytext=(3.5, means[4] - 8),
                fontsize=9, color="#e74c3c",
                arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.2))

    ax.axhline(73.64, color="#95a5a6", linestyle="--",
               linewidth=1.2, alpha=0.8, label="BERT-only baseline (73.6%)")

    success_patch = mpatches.Patch(color="#27ae60", label="Improvement")
    failure_patch = mpatches.Patch(color="#e74c3c", label="Regression / Bug")
    ax.legend(handles=[success_patch, failure_patch,
                        plt.Line2D([0], [0], color="#95a5a6", linestyle="--",
                                   label="BERT-only baseline (73.6%)")],
              loc="lower right")

    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_ylabel("Test F1-Weighted (%)")
    ax.set_ylim(40, 85)
    ax.set_title("Iterative Improvement of ours_full — MVSA-Single")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out = FIGS / "fig2_iteration_progress.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 3 — Incongruence subset analysis
# ─────────────────────────────────────────────────────────────────────────────

def fig3_incongruence_analysis():
    models_cfg = [
        ("baseline_text",  "BERT-only",        RESULTS),
        ("baseline_concat","Concat",            RESULTS),
        ("ours_base",      "Cross-Attn\nBERT+ViT", RESULTS),
        ("ours_full",      "Ours+IDM\nBERT+ViT",   RESULTS),
        ("ours_base_clip", "Cross-Attn\nCLIP",  RESULTS),
        ("ours_full_clip", "Ours+IDM\nCLIP",    RESULTS),
    ]

    labels, overall_m, overall_s, incong_m, incong_s = [], [], [], [], []

    for cfg, label, src in models_cfg:
        recs = load_jsons(src, f"{cfg}_seed*_mvsa_single.json")
        ov   = [r.get("test_accuracy")               for r in recs if r.get("test_accuracy")]
        ic   = [r.get("incongruence_subset_accuracy") for r in recs if r.get("incongruence_subset_accuracy")]
        om, os_ = mean_std(ov)
        im, is_ = mean_std(ic) if ic else (None, 0.0)
        labels.append(label)
        overall_m.append(om * 100)
        overall_s.append(os_ * 100)
        incong_m.append(im * 100 if im else 0)
        incong_s.append(is_ * 100)

    x     = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(13, 6))

    b1 = ax.bar(x - width / 2, overall_m, width, yerr=overall_s,
                label="Overall Accuracy", color="#3498db",
                capsize=5, edgecolor="white", linewidth=1.2)
    b2 = ax.bar(x + width / 2, incong_m,  width, yerr=incong_s,
                label="Incongruent Subset Acc.\n(proj_sim < 0.3)",
                color="#e74c3c", capsize=5, edgecolor="white", linewidth=1.2)

    # annotate N/A for models without incongruence metric
    for i, (label, im) in enumerate(zip(labels, incong_m)):
        if im == 0:
            ax.text(i + width / 2, 3, "N/A", ha="center",
                    va="bottom", fontsize=9, color="#7f8c8d")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 90)
    ax.set_title("Overall vs Incongruent-Subset Accuracy\n"
                 "(CLIP models show IDM functioning correctly — Incong-Acc separates from Overall)")
    ax.legend(loc="upper left")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()

    out = FIGS / "fig3_incongruence_analysis.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 4 — Confusion matrix (best model: ours_full_clip seed2222)
# ─────────────────────────────────────────────────────────────────────────────

def fig4_confusion_matrix():
    # Find best seed for ours_full_clip
    recs = load_jsons(RESULTS, "ours_full_clip_seed*_mvsa_single.json")
    if not recs:
        print("  ⚠ No ours_full_clip results found, skipping fig4.")
        return

    best = max(recs, key=lambda r: r.get("test_f1_weighted") or 0)
    cm   = np.array(best["confusion_matrix"])
    seed = best.get("seed", "?")
    f1   = best.get("test_f1_weighted", 0)

    # Normalise by row (true label) for percentage view
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Raw counts
    sns.heatmap(cm, annot=True, fmt="d",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                cmap="Blues", linewidths=0.5, linecolor="white",
                ax=axes[0], annot_kws={"size": 13})
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].set_title(f"Confusion Matrix — Count\nous_full_clip  seed={seed}  F1-W={f1:.4f}")

    # Normalised percentages
    sns.heatmap(cm_norm, annot=True, fmt=".1f",
                xticklabels=LABEL_NAMES, yticklabels=LABEL_NAMES,
                cmap="Blues", linewidths=0.5, linecolor="white",
                ax=axes[1], annot_kws={"size": 13},
                vmin=0, vmax=100)
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].set_title("Confusion Matrix — Row-Normalised (%)")

    fig.tight_layout()
    out = FIGS / "fig4_confusion_matrix.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 5 — Training curves (loss + val_F1 over epochs)
# ─────────────────────────────────────────────────────────────────────────────

_EPOCH_RE = re.compile(
    r"Epoch\s+(\d+)\s*\|\s*train_loss=([\d.]+)\s*\|.*val_f1=([\d.]+)"
)


def parse_log(log_path: Path) -> tuple[list[int], list[float], list[float]]:
    epochs, losses, f1s = [], [], []
    for line in log_path.read_text(errors="replace").splitlines():
        m = _EPOCH_RE.search(line)
        if m:
            epochs.append(int(m.group(1)))
            losses.append(float(m.group(2)))
            f1s.append(float(m.group(3)))
    return epochs, losses, f1s


def fig5_training_curves():
    # Select representative logs: best seed for each key model
    configs_to_plot = [
        ("ours_full_seed2222",       "Ours+IDM BERT+ViT",  "#3498db",  "-"),
        ("ours_full_clip_seed2222",  "Ours+IDM CLIP",       "#e74c3c",  "-"),
        ("baseline_text_seed2222",   "BERT-only baseline",  "#95a5a6",  "--"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ax_loss, ax_f1 = axes

    for log_stem, label, color, ls in configs_to_plot:
        log_path = LOGS / f"{log_stem}.log"
        if not log_path.exists():
            print(f"  ⚠ Log not found: {log_path.name}")
            continue
        epochs, losses, f1s = parse_log(log_path)
        if not epochs:
            continue
        ax_loss.plot(epochs, losses, color=color, linestyle=ls,
                     linewidth=2, label=label, marker="o", markersize=3)
        ax_f1.plot(epochs, [v * 100 for v in f1s], color=color, linestyle=ls,
                   linewidth=2, label=label, marker="o", markersize=3)

    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
        ax.set_xlabel("Epoch")

    ax_loss.set_ylabel("Train Loss")
    ax_loss.set_title("Training Loss over Epochs")

    ax_f1.set_ylabel("Val F1-Weighted (%)")
    ax_f1.set_title("Validation F1 over Epochs")
    ax_f1.set_ylim(0, 85)

    # Mark freeze→unfreeze boundary
    for ax in axes:
        ax.axvline(x=3, color="#e67e22", linestyle=":", linewidth=1.5,
                   alpha=0.7, label="Encoders unfrozen")

    axes[0].legend()
    axes[1].legend()

    fig.suptitle("Training Curves — Key Models (seed=2222)", fontsize=14, y=1.01)
    fig.tight_layout()

    out = FIGS / "fig5_training_curves.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("Generating figures...")
    fig1_model_comparison()
    fig2_iteration_progress()
    fig3_incongruence_analysis()
    fig4_confusion_matrix()
    fig5_training_curves()
    print(f"\nAll figures saved to: {FIGS}")


if __name__ == "__main__":
    main()
