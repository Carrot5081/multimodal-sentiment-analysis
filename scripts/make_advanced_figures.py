"""
Generate Fig 6 (Grad-CAM) and Fig 7 (t-SNE) for the presentation.

Usage (run from project root on the GPU server):
    python scripts/make_advanced_figures.py

Outputs in results/figures/:
    fig6_gradcam.png   — heatmap overlays on real MVSA images
    fig7_tsne.png      — 2×2 feature space visualization
"""

import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from sklearn.manifold import TSNE
from transformers import BertTokenizer, CLIPTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import clip_val_test_transform, val_test_transform
from src.model import MultimodalSentimentModel

FIGS     = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

LABEL_NAMES   = ["Negative", "Neutral", "Positive"]
LABEL_COLORS  = ["#e74c3c",  "#95a5a6",  "#2ecc71"]
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.rcParams.update({
    "font.family":     "DejaVu Sans",
    "font.size":       12,
    "axes.titlesize":  13,
    "figure.dpi":      150,
    "axes.spines.top":   False,
    "axes.spines.right": False,
})


# ─────────────────────────────────────────────────────────────────────────────
# Model + data loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_model(config_path: Path, ckpt_path: Path) -> MultimodalSentimentModel:
    cfg        = yaml.safe_load(config_path.read_text())
    model      = MultimodalSentimentModel(cfg)
    state      = torch.load(ckpt_path, map_location="cpu")
    own_state  = model.state_dict()

    # Filter out any keys whose shape changed between training runs
    compatible = {k: v for k, v in state.items()
                  if k in own_state and v.shape == own_state[k].shape}
    mismatched = [k for k in state if k in own_state
                  and state[k].shape != own_state[k].shape]
    if mismatched:
        print(f"  [warn] Shape mismatch — keeping random init for: {mismatched}")

    model.load_state_dict(compatible, strict=False)
    return model.to(DEVICE).eval()


def load_test_records(json_path: Path) -> list[dict]:
    return json.loads(json_path.read_text())


def get_tokenizer(use_clip: bool):
    if use_clip:
        return CLIPTokenizer.from_pretrained("openai/clip-vit-base-patch16")
    return BertTokenizer.from_pretrained("bert-base-uncased")


# ─────────────────────────────────────────────────────────────────────────────
# Feature extraction for t-SNE
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def extract_features(
    model: MultimodalSentimentModel,
    records: list[dict],
    tokenizer,
    transform,
    max_length: int,
) -> dict:
    """Run inference on all records and return feature arrays + labels."""
    text_feats, image_feats, fused_feats, labels, preds = [], [], [], [], []

    # Hook to capture pre-classifier (fused) representation
    captured = []
    handle = model.classifier.register_forward_pre_hook(
        lambda m, inp: captured.append(inp[0].detach().cpu())
    )

    for rec in records:
        img_path = ROOT / rec["image_path"]
        try:
            img = Image.open(img_path).convert("RGB")
        except OSError:
            continue

        pv   = transform(img).unsqueeze(0).to(DEVICE)
        enc  = tokenizer(rec["text"], max_length=max_length,
                         padding="max_length", truncation=True,
                         return_tensors="pt")
        ids  = enc["input_ids"].to(DEVICE)
        mask = enc["attention_mask"].to(DEVICE)

        logits = model(ids, mask, pv)
        pred   = logits.argmax(dim=-1).item()

        if model.text_feat is not None:
            text_feats.append(model.text_feat.squeeze(0).cpu())
        if model.image_feat is not None:
            image_feats.append(model.image_feat.squeeze(0).cpu())
        if captured:
            fused_feats.append(captured.pop(0).squeeze(0))

        labels.append(rec["label"])
        preds.append(pred)

    handle.remove()

    return {
        "text_feats":  torch.stack(text_feats).numpy()  if text_feats  else None,
        "image_feats": torch.stack(image_feats).numpy() if image_feats else None,
        "fused_feats": torch.stack(fused_feats).numpy() if fused_feats else None,
        "labels":      np.array(labels),
        "preds":       np.array(preds),
    }


def run_tsne(features: np.ndarray, perplexity: int = 30) -> np.ndarray:
    return TSNE(n_components=2, perplexity=perplexity,
                random_state=42, max_iter=1000).fit_transform(features)


def scatter_tsne(ax, xy: np.ndarray, labels: np.ndarray, title: str) -> None:
    for cls_idx, (name, color) in enumerate(zip(LABEL_NAMES, LABEL_COLORS)):
        mask = labels == cls_idx
        ax.scatter(xy[mask, 0], xy[mask, 1], c=color, label=name,
                   alpha=0.65, s=18, edgecolors="none")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(markerscale=2, fontsize=10)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 7 — t-SNE
# ─────────────────────────────────────────────────────────────────────────────

def fig7_tsne():
    print("  Loading models...")
    clip_cfg  = ROOT / "configs" / "ours_full_clip.yaml"
    clip_ckpt = ROOT / "checkpoints" / "ours_full_clip" / "best_model.pt"
    bvit_cfg  = ROOT / "configs" / "ours_full.yaml"
    bvit_ckpt = ROOT / "checkpoints" / "ours_full" / "best_model.pt"

    clip_model = load_model(clip_cfg, clip_ckpt)
    bvit_model = load_model(bvit_cfg, bvit_ckpt)

    test_json = ROOT / "data" / "processed" / "mvsa_single" / "test.json"
    records   = load_test_records(test_json)

    print("  Extracting CLIP features...")
    clip_data = extract_features(clip_model, records,
                                 get_tokenizer(True),  clip_val_test_transform, 77)

    print("  Extracting BERT+ViT features...")
    bvit_data = extract_features(bvit_model, records,
                                 get_tokenizer(False), val_test_transform, 128)

    print("  Running t-SNE (4 panels)...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    panels = [
        (axes[0, 0], clip_data["text_feats"],  clip_data["labels"],
         "CLIP Text Features\n(after text encoder)"),
        (axes[0, 1], clip_data["image_feats"], clip_data["labels"],
         "CLIP Image Features\n(after vision encoder)"),
        (axes[1, 0], clip_data["fused_feats"], clip_data["labels"],
         "CLIP Fused Features\n(after Cross-Attn + IDM) ← used for classification"),
        (axes[1, 1], bvit_data["fused_feats"], bvit_data["labels"],
         "BERT+ViT Fused Features\n(after Cross-Attn + IDM)"),
    ]

    for ax, feats, labels, title in panels:
        if feats is None:
            ax.text(0.5, 0.5, "No features", transform=ax.transAxes, ha="center")
            continue
        xy = run_tsne(feats)
        scatter_tsne(ax, xy, labels, title)

    # Highlight the key comparison with a box
    for ax in [axes[1, 0], axes[1, 1]]:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(2)
        axes[1, 0].spines["bottom"].set_color("#e74c3c")
        axes[1, 0].spines["top"].set_color("#e74c3c")
        axes[1, 0].spines["left"].set_color("#e74c3c")
        axes[1, 0].spines["right"].set_color("#e74c3c")

    fig.suptitle("Feature Space Visualization (t-SNE)\n"
                 "MVSA-Single Test Set — coloured by sentiment class",
                 fontsize=14, y=1.01)
    fig.tight_layout()

    out = FIGS / "fig7_tsne.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 6 — Grad-CAM
# ─────────────────────────────────────────────────────────────────────────────

def reshape_transform_vit(tensor, height=14, width=14):
    """Reshape ViT patch tokens [B, N+1, D] → spatial grid [B, D, H, W]."""
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    return result.transpose(2, 3).transpose(1, 2)


class CLIPWrapper(torch.nn.Module):
    """Wraps the full model; GradCAM varies only pixel_values."""
    def __init__(self, model, input_ids, attention_mask, target_class):
        super().__init__()
        self.model          = model
        self.input_ids      = input_ids
        self.attention_mask = attention_mask
        self.target_class   = target_class

    def forward(self, pixel_values):
        logits = self.model(self.input_ids, self.attention_mask, pixel_values)
        return logits[:, self.target_class].unsqueeze(-1)


def fig6_gradcam():
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    print("  Loading CLIP model for Grad-CAM...")
    clip_cfg  = ROOT / "configs" / "ours_full_clip.yaml"
    clip_ckpt = ROOT / "checkpoints" / "ours_full_clip" / "best_model.pt"
    model     = load_model(clip_cfg, clip_ckpt)
    tokenizer = get_tokenizer(True)

    test_json = ROOT / "data" / "processed" / "mvsa_single" / "test.json"
    records   = load_test_records(test_json)

    # Run inference and collect 2 correct examples per class
    print("  Selecting representative examples...")
    selected: dict[int, list] = {0: [], 1: [], 2: []}
    target_per_class = 2

    with torch.no_grad():
        for rec in records:
            if all(len(v) >= target_per_class for v in selected.values()):
                break
            true_label = rec["label"]
            if len(selected[true_label]) >= target_per_class:
                continue
            img_path = ROOT / rec["image_path"]
            try:
                img_orig = Image.open(img_path).convert("RGB").resize((224, 224))
            except OSError:
                continue

            pv  = clip_val_test_transform(img_orig).unsqueeze(0).to(DEVICE)
            enc = tokenizer(rec["text"], max_length=77, padding="max_length",
                            truncation=True, return_tensors="pt")
            ids  = enc["input_ids"].to(DEVICE)
            mask = enc["attention_mask"].to(DEVICE)

            logits = model(ids, mask, pv)
            pred   = logits.argmax(dim=-1).item()
            if pred == true_label:                        # only correct predictions
                selected[true_label].append({
                    "img_orig": img_orig,
                    "pv": pv, "ids": ids, "mask": mask,
                    "text": rec["text"][:60],
                    "label": true_label, "pred": pred,
                })

    # Flatten to 6 examples: neg×2, neu×2, pos×2
    examples = [ex for cls in [0, 1, 2] for ex in selected[cls]]
    if not examples:
        print("  ⚠ No valid examples found for Grad-CAM, skipping.")
        return

    # Target: last encoder layer of CLIP vision model
    target_layer = model.image_encoder.vision_model.encoder.layers[-1].layer_norm1

    print(f"  Generating Grad-CAM for {len(examples)} examples...")
    n_cols = 3   # original | heatmap | side-by-side
    n_rows = len(examples)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(13, n_rows * 3.5))
    if n_rows == 1:
        axes = axes[None, :]

    col_titles = ["Original Image", "Grad-CAM Heatmap", "Overlay + Prediction"]
    for j, t in enumerate(col_titles):
        axes[0, j].set_title(t, fontsize=12, fontweight="bold")

    for i, ex in enumerate(examples):
        pv, ids, mask = ex["pv"], ex["ids"], ex["mask"]
        pred_cls = ex["pred"]

        wrapper = CLIPWrapper(model, ids, mask, pred_cls)
        cam     = GradCAM(
            model=wrapper,
            target_layers=[target_layer],
            reshape_transform=reshape_transform_vit,
        )
        grayscale = cam(input_tensor=pv, targets=None)   # [1, H, W]
        grayscale = grayscale[0]

        img_np  = np.array(ex["img_orig"]).astype(np.float32) / 255.0
        overlay = show_cam_on_image(img_np, grayscale, use_rgb=True)

        border_color = LABEL_COLORS[ex["label"]]
        label_name   = LABEL_NAMES[ex["label"]]

        # Col 0: original
        axes[i, 0].imshow(ex["img_orig"])
        axes[i, 0].set_ylabel(f"{label_name}", color=border_color,
                               fontsize=11, fontweight="bold", rotation=0,
                               labelpad=55, va="center")

        # Col 1: pure heatmap
        axes[i, 1].imshow(grayscale, cmap="jet")

        # Col 2: overlay + text
        axes[i, 2].imshow(overlay)
        short_text = ex["text"] if len(ex["text"]) <= 50 else ex["text"][:47] + "..."
        axes[i, 2].set_xlabel(f'"{short_text}"', fontsize=8,
                               style="italic", labelpad=4)

        for col in range(n_cols):
            axes[i, col].set_xticks([])
            axes[i, col].set_yticks([])
            for spine in axes[i, col].spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(border_color)
                spine.set_linewidth(2)

    # Legend
    patches = [plt.Rectangle((0, 0), 1, 1, color=c, label=n)
               for c, n in zip(LABEL_COLORS, LABEL_NAMES)]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               fontsize=11, title="True Sentiment Class", title_fontsize=11,
               bbox_to_anchor=(0.5, -0.01))

    fig.suptitle("Grad-CAM — Where the CLIP Vision Encoder Attends\n"
                 "(ours_full_clip, correctly classified examples)",
                 fontsize=14, y=1.01)
    fig.tight_layout()

    out = FIGS / "fig6_gradcam.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {out.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=== Fig 7: t-SNE ===")
    fig7_tsne()
    print("\n=== Fig 6: Grad-CAM ===")
    fig6_gradcam()
    print(f"\nDone. Figures saved to {FIGS}")


if __name__ == "__main__":
    main()
