import torch
import torch.nn as nn


class CrossAttentionFusion(nn.Module):
    """
    Bidirectional cross-attention between text and image features.

    Steps:
      1. text_enhanced  = MHA(Q=text,  K=image, V=image)
      2. image_enhanced = MHA(Q=image, K=text,  V=text)
      3. fused = LayerNorm(cat([text_enhanced, image_enhanced]))

    Args:
        embed_dim: feature dimension of each encoder output.
                   768 for BERT + ViT,  512 for CLIP.
    Output dim = embed_dim * 2  (1536 for BERT+ViT, 1024 for CLIP).
    """

    NUM_HEADS = 8
    DROPOUT   = 0.1

    def __init__(self, embed_dim: int = 768) -> None:
        super().__init__()
        self.embed_dim  = embed_dim
        self.output_dim = embed_dim * 2

        self.text_to_image_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=self.NUM_HEADS,
            dropout=self.DROPOUT, batch_first=True,
        )
        self.image_to_text_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=self.NUM_HEADS,
            dropout=self.DROPOUT, batch_first=True,
        )
        self.layer_norm = nn.LayerNorm(self.output_dim)

    def forward(
        self,
        text_feat: torch.Tensor,
        image_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            text_feat:  [B, embed_dim]
            image_feat: [B, embed_dim]
        Returns:
            fused:          [B, embed_dim*2]
            text_enhanced:  [B, embed_dim]
            image_enhanced: [B, embed_dim]
        """
        t = text_feat.unsqueeze(1)    # [B, 1, D]
        v = image_feat.unsqueeze(1)   # [B, 1, D]

        t_enh, _ = self.text_to_image_attn(query=t, key=v, value=v)
        t_enh = t_enh.squeeze(1)      # [B, D]

        v_enh, _ = self.image_to_text_attn(query=v, key=t, value=t)
        v_enh = v_enh.squeeze(1)      # [B, D]

        fused = self.layer_norm(torch.cat([t_enh, v_enh], dim=-1))  # [B, D*2]
        return fused, t_enh, v_enh
