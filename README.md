# Multimodal Sentiment Analysis with Incongruence Detection Module

**Language**: **English** | [中文](README.zh-CN.md)

> Image-text multimodal sentiment analysis · MVSA-Single · CLIP ViT-B/16 + Cross-Attention + IDM

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-orange)](https://pytorch.org)
[![CLIP](https://img.shields.io/badge/Encoder-CLIP_ViT--B/16-green)](https://openai.com/research/clip)
[![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey)](https://creativecommons.org/licenses/by-nc/4.0/)

---

## Overview

Given a social media image and its accompanying text, classify the overall sentiment as **Positive / Neutral / Negative**.

**Why multimodal?** Social media posts frequently exhibit image-text incongruence — for example, a caption reading "What a great day!" paired with a visually gloomy image. Such sarcasm and irony cases cannot be reliably resolved from either modality alone. Our model jointly encodes both and explicitly handles mismatches via the **Incongruence Detection Module (IDM)**.

---

## Model Architecture

```
Text  ──→  CLIP Text Encoder  ──→ [B, 512] ──┐
           (openai/clip-vit-base-patch16)      ├──→ CrossAttentionFusion ──→ IDM ──→ Classifier ──→ 3 classes
Image ──→  CLIP Image Encoder ──→ [B, 512] ──┘
           (openai/clip-vit-base-patch16)
```

### Key Components

**① CLIP Encoders**

We use the text tower and vision tower of CLIP (Contrastive Language-Image Pre-training, OpenAI), pre-trained on 400 million image-text pairs. The two encoders are jointly optimised via contrastive loss, so their outputs naturally reside in the **same semantic space** — enabling effective cross-attention and cosine similarity without any additional alignment.

> Comparison: BERT + ViT encoders are trained independently. Their feature spaces are misaligned, which caused the IDM cosine gate to degenerate (see Experiment History below).

**② Bidirectional Cross-Attention Fusion**

```
text_enhanced  = MHA(Q=text,  K=image, V=image)   # text queries image
image_enhanced = MHA(Q=image, K=text,  V=text)    # image queries text
fused = LayerNorm(concat(text_enhanced, image_enhanced))  →  [B, 1024]
```

8 attention heads, dropout = 0.1. Each modality attends to the other, enabling symmetric cross-modal interaction.

**③ Incongruence Detection Module (IDM) — Core Contribution**

```python
# Project both features to a shared 256-dim L2-normalised space
sim  = cosine_similarity(proj(text_feat), proj(image_feat))   # [B]
gate = sigmoid(Linear(sim))                                    # [B, 1]

# Compute difference-based correction, scaled by the gate
diff       = |text_feat - image_feat|          # [B, 512]
correction = MLP(diff)                         # [B, 1024]
output     = fused + gate * correction
```

When text and image are **congruent** (high cosine similarity), the gate is small and the correction is suppressed. When they are **incongruent** (sarcasm/irony), the gate is large and the correction is amplified. The 256-dim projection space ensures stable similarity estimates during early training.

**④ Classifier Head**

```
Linear(1024, 512) → ReLU → Dropout(0.3) → Linear(512, 3)
```

**⑤ Training Strategy**

- **Epochs 1–3**: CLIP encoders frozen; only fusion layer, IDM, and classifier are trained
- **Epoch 4+**: Full fine-tuning; encoders use a smaller learning rate (1e-5) to preserve pre-trained alignment
- **LR Schedule**: Cosine annealing with linear warmup (warmup ratio = 0.1)
- **Loss**: Class-weighted cross-entropy to handle label imbalance

---

## Dataset

**MVSA-Single** (Multi-View Sentiment Analysis Single)

| Property | Value |
|---|---|
| Source | Real Twitter image-text post pairs |
| Valid samples | 4,820 pairs |
| Train / Val / Test | 3,855 / 483 / 482 (80/10/10, stratified) |
| Class distribution (train) | Negative 973 · Neutral 1,497 · Positive 1,385 |
| Download | [Kaggle: vincemarcs/mvsasingle](https://www.kaggle.com/datasets/vincemarcs/mvsasingle) |

---

## Results

### Final Comparison (mean ± std over 3 seeds)

| Model | Encoder | F1-Weighted | Accuracy | Incong-Acc |
|---|---|---|---|---|
| Baseline: ViT-only | ViT-B/16 | 47.45% ± 0.94% | 47.51% | — |
| Baseline: BERT-only | BERT-base | 73.64% ± 0.77% | 73.58% | — |
| Baseline: Concat | BERT + ViT | 73.37% ± 1.53% | 73.31% | 73.31% |
| Ours-base (no IDM) | BERT + ViT | 74.70% ± 0.72% | 74.62% | 74.62% |
| Ours-full (+ IDM) | BERT + ViT | 74.52% ± 0.73% | 74.55% | 74.55% |
| Ours-base-CLIP (no IDM) | CLIP ViT-B/16 | 73.01% ± 1.17% | 73.03% | 73.69% |
| **Ours-full-CLIP (+ IDM)** | **CLIP ViT-B/16** | **75.05% ± 1.74%** | **74.97%** | **75.22%** |

**Best single run (Seed 2222): F1-Weighted = 76.69%**

![Model Comparison](results/figures/fig1_model_comparison.png)

### Three Validation Signals

| Signal | Result |
|---|---|
| ours_full_clip > ours_base_clip | ✅ +2.04% — IDM is effective in CLIP feature space |
| ours_full_clip > BERT-only baseline | ✅ +1.41% — multimodal beats single-modal text |
| Incong-Acc ≠ Overall Acc (CLIP) | ✅ Cosine gate works; IDM distinguishes incongruent samples |

> **Note**: In the BERT + ViT variant, Incong-Acc equals Overall Acc — all test samples have cosine similarity < 0.3, meaning the gate degenerates to a constant in a misaligned feature space. Switching to CLIP eliminates this issue.

---

## Experiment History

The project underwent 5 systematic iterations, each with a clear technical motivation and measurable outcome.

![Iteration Progress](results/figures/fig2_iteration_progress.png)

| Version | Change | F1-W (ours_full) | Finding |
|---|---|---|---|
| **V1** | BERT+ViT, patience=3, batch=32 | 72.31% | Early stopping too aggressive; fusion underfitted |
| **V2** | patience=7, batch=64, IDM projection fix | 74.52% | Beats BERT-only baseline; IDM still marginal |
| **V3** | CLIP encoders, **wrong tokenizer** | 53.14% 💥 | BertTokenizer fed to CLIP → text features are noise |
| **V4** ⭐ | Fixed CLIPTokenizer | **75.05%** | All three validation signals satisfied |
| **V5** | encoder_lr halved + label_smoothing=0.1 | 72.89% | Over-tuning destroyed CLIP pre-trained alignment |

### V3 Lesson: Tokenizer Mismatch

`train.py` had `BertTokenizer` hardcoded regardless of encoder backend. With CLIP's vocabulary of 49,408 tokens vs BERT's 30,522, feeding BERT token IDs into a CLIP text model produces entirely wrong embeddings. F1 collapsed from 75% to 53% — a clear demonstration of how a single misconfiguration can break a multimodal pipeline.

---

## Visualisations

### Incongruence Subset Analysis

![Incongruence Analysis](results/figures/fig3_incongruence_analysis.png)

In CLIP-based models, Incong-Acc separates from Overall Acc, confirming IDM correctly identifies and compensates incongruent samples.

### Confusion Matrix (best model, Seed 2222)

![Confusion Matrix](results/figures/fig4_confusion_matrix.png)

The most frequent confusion is between **Negative and Neutral**, a known annotation challenge in the MVSA dataset.

### Training Curves

![Training Curves](results/figures/fig5_training_curves.png)

The vertical dashed line at Epoch 3 marks the encoder unfreeze point. CLIP (red) converges faster than BERT+ViT (blue), reflecting the benefit of pre-aligned features.

### Feature Space Visualisation (t-SNE)

![t-SNE](results/figures/fig7_tsne.png)

CLIP fused features (bottom-left, red border) show cleaner class separation than BERT+ViT fused features (bottom-right), providing a feature-level explanation for the performance gap.

### Attention Heatmap (Grad-CAM)

![Grad-CAM](results/figures/fig6_gradcam.png)

The CLIP vision encoder attends to semantically meaningful regions (faces, main subjects) rather than random background areas, confirming the model is not a black box.

---

## Setup

```bash
pip install -r requirements.txt
```

Core dependencies: `torch==2.1.2+cu121` · `transformers==4.38.2` · `gradio==4.21.0`

---

## Reproducing Results

> ⚠️ The core algorithm (IDM, model assembly, training loop) is not included in this repository. The following scripts work with the provided result files.

```bash
# Print result summary table
python scripts/summarise_results.py

# Regenerate paper figures (requires results/*.json)
python scripts/make_figures.py
```

---

## References

1. Niu, T. et al. "Sentiment Analysis on Multi-view Social Data." *MMM 2016.*
2. Devlin, J. et al. "BERT: Pre-training of Deep Bidirectional Transformers." *NAACL 2019.*
3. Dosovitskiy, A. et al. "An Image is Worth 16×16 Words." *ICLR 2021.*
4. Radford, A. et al. "Learning Transferable Visual Models From Natural Language Supervision." *ICML 2021.*
5. Vaswani, A. et al. "Attention Is All You Need." *NeurIPS 2017.*
6. Selvaraju, R. R. et al. "Grad-CAM: Visual Explanations from Deep Networks." *ICCV 2017.*

---

## License

Experimental results, configuration files, and documentation are released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Core algorithm implementation is not open-sourced.
