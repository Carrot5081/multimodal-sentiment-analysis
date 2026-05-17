import torch
import torch.nn as nn
from transformers import BertModel, CLIPModel, ViTModel


# ─────────────────────────────────────────────────────────────────────────────
# BERT + ViT  (independent pre-training — feature spaces misaligned)
# ─────────────────────────────────────────────────────────────────────────────

class TextEncoder(nn.Module):
    """BERT [CLS] → [B, 768]"""
    MODEL_NAME  = "bert-base-uncased"
    HIDDEN_SIZE = 768

    def __init__(self) -> None:
        super().__init__()
        self.bert = BertModel.from_pretrained(self.MODEL_NAME)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]

    def freeze(self)   -> None: _set_grad(self.bert, False)
    def unfreeze(self) -> None: _set_grad(self.bert, True)


class ImageEncoder(nn.Module):
    """ViT [CLS] patch → [B, 768]"""
    MODEL_NAME  = "google/vit-base-patch16-224"
    HIDDEN_SIZE = 768

    def __init__(self) -> None:
        super().__init__()
        self.vit = ViTModel.from_pretrained(self.MODEL_NAME)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.vit(pixel_values=pixel_values).last_hidden_state[:, 0, :]

    def freeze(self)   -> None: _set_grad(self.vit, False)
    def unfreeze(self) -> None: _set_grad(self.vit, True)


# ─────────────────────────────────────────────────────────────────────────────
# CLIP  (joint image-text pre-training — feature spaces already aligned)
#
# Key detail: CLIPVisionModel.pooler_output is 768-dim (ViT-B hidden size).
# The 512-dim CLIP embedding requires applying clip.visual_projection on top.
# Same for text: CLIPTextModel.pooler_output (512) → text_projection → 512.
# We load CLIPModel once and extract the sub-modules + projections.
# ─────────────────────────────────────────────────────────────────────────────

CLIP_MODEL_NAME = "openai/clip-vit-base-patch16"


class CLIPTextEncoder(nn.Module):
    """
    CLIP text encoder → L2-normalised [B, 512].
    Extracts text_model + text_projection from CLIPModel.
    """
    MODEL_NAME  = CLIP_MODEL_NAME
    HIDDEN_SIZE = 512

    def __init__(self, clip: CLIPModel | None = None) -> None:
        super().__init__()
        clip = clip or CLIPModel.from_pretrained(self.MODEL_NAME)
        self.text_model      = clip.text_model        # hidden: 512
        self.text_projection = clip.text_projection   # Linear(512, 512)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        pooled = self.text_model(
            input_ids=input_ids, attention_mask=attention_mask
        ).pooler_output                                     # [B, 512]
        return self.text_projection(pooled)                # [B, 512]

    def freeze(self) -> None:
        _set_grad(self.text_model,      False)
        _set_grad(self.text_projection, False)

    def unfreeze(self) -> None:
        _set_grad(self.text_model,      True)
        _set_grad(self.text_projection, True)


class CLIPImageEncoder(nn.Module):
    """
    CLIP vision encoder → L2-normalised [B, 512].
    Extracts vision_model (ViT-B/16, hidden=768) + visual_projection (768→512).
    """
    MODEL_NAME  = CLIP_MODEL_NAME
    HIDDEN_SIZE = 512

    def __init__(self, clip: CLIPModel | None = None) -> None:
        super().__init__()
        clip = clip or CLIPModel.from_pretrained(self.MODEL_NAME)
        self.vision_model      = clip.vision_model       # hidden: 768
        self.visual_projection = clip.visual_projection  # Linear(768, 512)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pooled = self.vision_model(
            pixel_values=pixel_values
        ).pooler_output                                     # [B, 768]
        return self.visual_projection(pooled)              # [B, 512]

    def freeze(self) -> None:
        _set_grad(self.vision_model,      False)
        _set_grad(self.visual_projection, False)

    def unfreeze(self) -> None:
        _set_grad(self.vision_model,      True)
        _set_grad(self.visual_projection, True)


# ─────────────────────────────────────────────────────────────────────────────
# Shared CLIP loader — avoids downloading the model twice
# ─────────────────────────────────────────────────────────────────────────────

def load_clip_encoders() -> tuple[CLIPTextEncoder, CLIPImageEncoder]:
    """Load CLIPModel once, share weights between text and image encoders."""
    clip = CLIPModel.from_pretrained(CLIP_MODEL_NAME)
    return CLIPTextEncoder(clip), CLIPImageEncoder(clip)


# ─────────────────────────────────────────────────────────────────────────────
# Helper
# ─────────────────────────────────────────────────────────────────────────────

def _set_grad(module: nn.Module, requires_grad: bool) -> None:
    for param in module.parameters():
        param.requires_grad = requires_grad
