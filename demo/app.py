"""
Gradio demo for the trained MultimodalSentimentModel.

Launch:
    python demo/app.py
    python demo/app.py --checkpoint checkpoints/ours_full/best_model.pt
                       --config    configs/ours_full.yaml
"""

import argparse
import re
import sys
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import BertTokenizer

# ── project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.dataset import val_test_transform
from src.model import MultimodalSentimentModel
from src.utils import get_device, load_config

LABEL_MAP = {0: "Negative 😞", 1: "Neutral 😐", 2: "Positive 😊"}
LABEL_COLORS = {0: "#e74c3c", 1: "#95a5a6", 2: "#2ecc71"}


# ─────────────────────────────────────────────────────────────────────────────
# Model loading
# ─────────────────────────────────────────────────────────────────────────────

def load_model(cfg: dict, ckpt_path: Path, device: torch.device) -> MultimodalSentimentModel:
    model = MultimodalSentimentModel.load(ckpt_path, cfg)
    model.to(device).eval()
    return model


# ─────────────────────────────────────────────────────────────────────────────
# Text cleaning (same as prepare_data.py)
# ─────────────────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"&[a-z]+;", "", text)
    return text.lower().strip()


# ─────────────────────────────────────────────────────────────────────────────
# Grad-CAM on ViT last-layer
# ─────────────────────────────────────────────────────────────────────────────

def compute_gradcam(
    model: MultimodalSentimentModel,
    pixel_values: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    original_image: np.ndarray,
) -> np.ndarray:
    """Return a [H, W, 3] heatmap overlay (uint8)."""
    try:
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
    except ImportError:
        return original_image

    # Target: last ViT block's layernorm
    try:
        target_layer = model.image_encoder.vit.encoder.layer[-1].layernorm_before
    except AttributeError:
        return original_image

    # GradCAM needs a wrapper that returns a single tensor
    class _Wrapper(torch.nn.Module):
        def __init__(self, m, ids, mask):
            super().__init__()
            self.m, self.ids, self.mask = m, ids, mask

        def forward(self, pv):
            return self.m(self.ids, self.mask, pv)

    wrapper = _Wrapper(model, input_ids, attention_mask)
    cam     = GradCAM(model=wrapper, target_layers=[target_layer])

    grayscale = cam(input_tensor=pixel_values)  # [1, H, W]
    grayscale = grayscale[0]

    img_float = original_image.astype(np.float32) / 255.0
    visualization = show_cam_on_image(img_float, grayscale, use_rgb=True)
    return visualization


# ─────────────────────────────────────────────────────────────────────────────
# Token saliency via BERT last-layer [CLS] attention
# ─────────────────────────────────────────────────────────────────────────────

def compute_token_saliency(
    model: MultimodalSentimentModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer: BertTokenizer,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Returns [(token, score), ...] for top-k tokens (suitable for gr.HighlightedText)."""
    if not hasattr(model, "text_encoder"):
        return []

    with torch.no_grad():
        outputs = model.text_encoder.bert(
            input_ids, attention_mask, output_attentions=True
        )

    # last layer attention: [B=1, heads, seq, seq]
    last_attn  = outputs.attentions[-1][0]          # [heads, seq, seq]
    cls_attn   = last_attn.mean(dim=0)[0]           # [seq_len]  (avg over heads, CLS row)

    # only consider non-padding tokens
    seq_len    = attention_mask[0].sum().item()
    cls_attn   = cls_attn[:seq_len]
    scores     = F.softmax(cls_attn, dim=0).cpu().numpy()

    tokens     = tokenizer.convert_ids_to_tokens(input_ids[0][:seq_len].tolist())
    top_k      = min(top_k, len(tokens))
    top_idx    = scores.argsort()[-top_k:][::-1]
    top_set    = set(top_idx.tolist())

    result = []
    for i, (tok, sc) in enumerate(zip(tokens, scores)):
        result.append((tok, float(sc) if i in top_set else None))
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Modality contribution pie chart
# ─────────────────────────────────────────────────────────────────────────────

def make_contribution_plot(model: MultimodalSentimentModel) -> plt.Figure | None:
    if model.text_enhanced is None or model.image_enhanced is None:
        return None

    t_norm = model.text_enhanced.norm().item()
    v_norm = model.image_enhanced.norm().item()
    total  = t_norm + v_norm if (t_norm + v_norm) > 0 else 1.0

    text_pct  = t_norm / total * 100
    image_pct = v_norm / total * 100

    fig, ax = plt.subplots(figsize=(4, 4))
    ax.pie(
        [text_pct, image_pct],
        labels=[f"Text\n{text_pct:.1f}%", f"Image\n{image_pct:.1f}%"],
        colors=["#3498db", "#e67e22"],
        startangle=90,
        wedgeprops={"edgecolor": "white", "linewidth": 2},
    )
    ax.set_title("Modality Contribution", fontsize=13)
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Confidence bar chart
# ─────────────────────────────────────────────────────────────────────────────

def make_confidence_plot(probs: list[float]) -> plt.Figure:
    labels = ["Negative", "Neutral", "Positive"]
    colors = [LABEL_COLORS[i] for i in range(3)]
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.barh(labels, [p * 100 for p in probs], color=colors, edgecolor="white")
    for bar, prob in zip(bars, probs):
        ax.text(
            bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{prob * 100:.1f}%", va="center", fontsize=10,
        )
    ax.set_xlim(0, 115)
    ax.set_xlabel("Confidence (%)")
    ax.set_title("Prediction Confidence")
    fig.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Main predict function
# ─────────────────────────────────────────────────────────────────────────────

def make_predict_fn(model, tokenizer, device, cfg):
    def predict(image: Image.Image, text: str):
        if image is None or not text.strip():
            return "Please provide both an image and text.", None, None, None, None

        cleaned = clean_text(text)

        # ── preprocess ────────────────────────────────────────────────────────
        pixel_values = val_test_transform(image.convert("RGB")).unsqueeze(0).to(device)
        encoding     = tokenizer(
            cleaned,
            max_length=128,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = encoding["input_ids"].to(device)
        attention_mask = encoding["attention_mask"].to(device)

        # ── forward ───────────────────────────────────────────────────────────
        with torch.no_grad():
            logits = model(input_ids, attention_mask, pixel_values)
            probs  = F.softmax(logits, dim=-1)[0].cpu().tolist()
        pred_idx   = int(torch.tensor(probs).argmax())
        pred_label = LABEL_MAP[pred_idx]

        # ── Grad-CAM ──────────────────────────────────────────────────────────
        original_np = np.array(image.convert("RGB").resize((224, 224)))
        heatmap     = compute_gradcam(
            model, pixel_values, input_ids, attention_mask, original_np
        )
        heatmap_img = Image.fromarray(heatmap)

        # ── Token saliency ────────────────────────────────────────────────────
        saliency = compute_token_saliency(model, input_ids, attention_mask, tokenizer)

        # ── Confidence chart ──────────────────────────────────────────────────
        conf_plot = make_confidence_plot(probs)

        # ── Modality contribution ─────────────────────────────────────────────
        contrib_plot = make_contribution_plot(model)

        return pred_label, conf_plot, heatmap_img, saliency, contrib_plot

    return predict


# ─────────────────────────────────────────────────────────────────────────────
# Gradio interface
# ─────────────────────────────────────────────────────────────────────────────

def build_interface(predict_fn) -> gr.Blocks:
    with gr.Blocks(title="Multimodal Sentiment Analysis") as demo:
        gr.Markdown("## Multimodal Sentiment Analysis\nUpload a social-media image and enter its caption.")

        with gr.Row():
            with gr.Column(scale=1):
                img_input  = gr.Image(type="pil", label="Image")
                txt_input  = gr.Textbox(label="Text / Caption", lines=3,
                                        placeholder="Enter post text here…")
                run_btn    = gr.Button("Analyse", variant="primary")
            with gr.Column(scale=2):
                label_out  = gr.Label(label="Sentiment")
                conf_out   = gr.Plot(label="Confidence")

        with gr.Row():
            cam_out    = gr.Image(label="Grad-CAM Heatmap")
            sal_out    = gr.HighlightedText(label="Token Saliency (top-5)",
                                            combine_adjacent=False)
            contrib_out = gr.Plot(label="Modality Contribution")

        run_btn.click(
            fn=predict_fn,
            inputs=[img_input, txt_input],
            outputs=[label_out, conf_out, cam_out, sal_out, contrib_out],
        )

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--checkpoint",
        default=str(ROOT / "checkpoints" / "ours_full" / "best_model.pt"),
        help="Path to model checkpoint",
    )
    p.add_argument(
        "--config",
        default=str(ROOT / "configs" / "ours_full.yaml"),
        help="Path to config YAML",
    )
    p.add_argument("--device", default=None)
    p.add_argument("--port",   type=int, default=7860)
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    device = get_device(args.device)
    cfg    = load_config(args.config)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {ckpt_path}\n"
            "Run training first: bash scripts/run_experiment.sh configs/ours_full.yaml"
        )

    print(f"Loading model from {ckpt_path} on {device}…")
    model     = load_model(cfg, ckpt_path, device)
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    predict_fn = make_predict_fn(model, tokenizer, device, cfg)
    interface  = build_interface(predict_fn)
    interface.launch(server_name="0.0.0.0", server_port=args.port, share=True)


if __name__ == "__main__":
    main()
