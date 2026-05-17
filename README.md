# Multimodal Sentiment Analysis with Incongruence Detection

> 图文多模态情感分析 | MVSA-Single | CLIP + CrossAttention + IDM

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-orange)](https://pytorch.org)
[![CLIP](https://img.shields.io/badge/Encoder-CLIP_ViT--B/16-green)](https://openai.com/research/clip)

---

## 任务简介

本项目解决**多模态情感分析（Multimodal Sentiment Analysis）**任务：给定一张社交媒体图片和配套文字，判断其情感倾向（正面 / 中性 / 负面）。

核心创新点是**不一致检测模块（Incongruence Detection Module，IDM）**：当图文情感不一致时（如讽刺、反讽场景），IDM 通过余弦相似度门控动态修正融合特征，提升模型对"难样本"的鲁棒性。

---

## 最终实验结果

| 模型 | 编码器 | F1-Weighted | Accuracy |
|---|---|---|---|
| Baseline: ViT-only | ViT-B/16 | 47.45% | 47.51% |
| Baseline: BERT-only | BERT-base | 73.64% | 73.58% |
| Baseline: Concat | BERT + ViT | 73.37% | 73.31% |
| Ours-base (Cross-Attn, no IDM) | BERT + ViT | 74.70% | 74.62% |
| Ours-full (Cross-Attn + IDM) | BERT + ViT | 74.52% | 74.55% |
| Ours-base-CLIP (Cross-Attn, no IDM) | CLIP ViT-B/16 | 73.01% | 73.03% |
| **Ours-full-CLIP (Cross-Attn + IDM)** | **CLIP ViT-B/16** | **75.05%** | **74.97%** |

**最佳单次成绩（Seed 2222）：F1-W = 76.69%**

### 模型对比图

![Model Comparison](results/figures/fig1_model_comparison.png)

### 迭代改进过程（V1 → V5）

![Iteration Progress](results/figures/fig2_iteration_progress.png)

### 不一致子集分析

![Incongruence Analysis](results/figures/fig3_incongruence_analysis.png)

---

## 模型架构

```
Text  → CLIP Text Encoder  → [B, 512] ─┐
                                        ├─→ CrossAttentionFusion → IDM → Classifier → 3类
Image → CLIP Image Encoder → [B, 512] ─┘
```

- **编码器**：`openai/clip-vit-base-patch16`（文本 + 图像共享，特征空间天然对齐）
- **融合**：双向跨模态注意力（8 heads），输出 1024 维
- **IDM**：余弦相似度门控 + 差异 MLP 修正

### 特征空间可视化（t-SNE）

![t-SNE](results/figures/fig7_tsne.png)

### 注意力热力图（Grad-CAM）

![Grad-CAM](results/figures/fig6_gradcam.png)

---

## 训练曲线

![Training Curves](results/figures/fig5_training_curves.png)

---

## 数据集

**MVSA-Single**（Multi-View Sentiment Analysis Single）

- 来源：Twitter 真实社交媒体图文帖子
- 有效样本：4,820 对（训练 3,855 / 验证 483 / 测试 482）
- 下载：[Kaggle vincemarcs/mvsasingle](https://www.kaggle.com/datasets/vincemarcs/mvsasingle)

---

## 环境配置

```bash
pip install -r requirements.txt
```

主要依赖：`torch==2.1.2` · `transformers==4.38.2` · `CLIP via HuggingFace`

---

## 详细说明

完整的实验设计、迭代过程、结果分析和复现指南见 [HANDOFF.md](HANDOFF.md)。

---

## 混淆矩阵（最优模型）

![Confusion Matrix](results/figures/fig4_confusion_matrix.png)

---

## License

本项目核心算法实现不开源。实验结果、配置文件与分析文档遵循
[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) —— 允许非商业引用，注明来源。
