# 多模态情感分析与不一致检测模块

**语言 / Language**: [English](README.md) | **中文**

> 图文多模态情感分析 · MVSA-Single · CLIP ViT-B/16 + CrossAttention + IDM

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1.2-orange)](https://pytorch.org)
[![CLIP](https://img.shields.io/badge/Encoder-CLIP_ViT--B/16-green)](https://openai.com/research/clip)
[![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey)](https://creativecommons.org/licenses/by-nc/4.0/)

---

## 任务简介

给定一张社交媒体图片和配套文字，判断其情感倾向：**正面（Positive） / 中性（Neutral） / 负面（Negative）**。

**为什么需要多模态？** 社交媒体帖子存在大量图文情感不一致（Incongruence）场景——例如文字写着"太棒了"，配图却是一幅令人沮丧的画面。这类讽刺（Sarcasm）和反讽（Irony）案例，单靠文字或图片都无法准确判断，必须联合建模两种模态。

---

## 模型架构

```
Text  ──→  CLIP Text Encoder  ──→ [B, 512] ──┐
           (openai/clip-vit-base-patch16)      ├──→ CrossAttentionFusion ──→ IDM ──→ Classifier ──→ 3类
Image ──→  CLIP Image Encoder ──→ [B, 512] ──┘
           (openai/clip-vit-base-patch16)
```

### 核心组件

**① CLIP 编码器（Encoders）**

使用 CLIP（Contrastive Language-Image Pre-training，OpenAI）的文本塔和视觉塔作为双编码器。CLIP 以 4 亿图文对进行对比学习预训练，两个编码器的输出天然位于同一语义空间（Semantic Space），使得跨模态注意力和余弦相似度计算直接有效，无需额外对齐。

> 对比选型：BERT + ViT 分别独立预训练，特征空间不对齐，实验证明其 IDM 余弦门控失效（见实验迭代部分）。

**② 双向跨模态注意力融合（CrossAttentionFusion）**

```
text_enhanced  = MHA(Q=text,  K=image, V=image)   # 文字查询图像
image_enhanced = MHA(Q=image, K=text,  V=text)    # 图像查询文字
fused = LayerNorm(concat(text_enhanced, image_enhanced))  → [B, 1024]
```

8 个注意力头，Dropout=0.1。让两种模态相互补充，而非单向依赖。

**③ 不一致检测模块（Incongruence Detection Module，IDM）— 核心创新**

```python
# 投影到共享 256 维空间，L2 归一化后计算相似度
sim  = cosine_similarity(proj(text_feat), proj(image_feat))   # [B]
gate = sigmoid(Linear(sim))                                    # [B, 1]

# 差异特征经 MLP 生成修正向量，由门控调节强度
diff       = |text_feat - image_feat|                          # [B, 512]
correction = MLP(diff)                                         # [B, 1024]
output     = fused + gate * correction
```

当图文情感一致时，`sim` 高，`gate` 小，修正弱；当图文不一致（讽刺/反讽）时，`sim` 低，`gate` 大，修正强。使用**投影空间**而非原始特征计算相似度，避免训练初期特征分布不稳定的问题。

**④ 分类头（Classifier Head）**

```
Linear(1024, 512) → ReLU → Dropout(0.3) → Linear(512, 3)
```

**⑤ 训练策略**

- 前 3 个 Epoch 冻结（Freeze）CLIP 编码器，让融合层先稳定
- Epoch 4 起全参数解冻（Unfreeze），编码器以更小学习率（1e-5）精细调整
- 余弦退火 + 预热调度（Cosine Annealing with Warmup）
- 类别加权交叉熵损失（Class-Weighted CrossEntropyLoss），应对类别不均衡

---

## 数据集

**MVSA-Single**（Multi-View Sentiment Analysis Single）

| 指标 | 数值 |
|---|---|
| 来源 | Twitter 真实社交媒体图文帖子 |
| 有效样本 | 4,820 对 |
| 训练 / 验证 / 测试 | 3,855 / 483 / 482（80/10/10，分层抽样） |
| 类别分布（训练集） | 负面 973 · 中性 1,497 · 正面 1,385 |
| 下载 | [Kaggle: vincemarcs/mvsasingle](https://www.kaggle.com/datasets/vincemarcs/mvsasingle) |

---

## 实验结果

### 最终对比（3 Seed 均值 ± 标准差）

| 模型 | 编码器 | F1-Weighted | Accuracy | Incong-Acc |
|---|---|---|---|---|
| Baseline: ViT-only | ViT-B/16 | 47.45% ± 0.94% | 47.51% | — |
| Baseline: BERT-only | BERT-base | 73.64% ± 0.77% | 73.58% | — |
| Baseline: Concat | BERT + ViT | 73.37% ± 1.53% | 73.31% | 73.31% |
| Ours-base（无 IDM） | BERT + ViT | 74.70% ± 0.72% | 74.62% | 74.62% |
| Ours-full（有 IDM） | BERT + ViT | 74.52% ± 0.73% | 74.55% | 74.55% |
| Ours-base-CLIP（无 IDM） | CLIP ViT-B/16 | 73.01% ± 1.17% | 73.03% | 73.69% |
| **Ours-full-CLIP（有 IDM）** | **CLIP ViT-B/16** | **75.05% ± 1.74%** | **74.97%** | **75.22%** |

**最佳单次成绩（Seed 2222）：F1-Weighted = 76.69%**

![模型对比图](results/figures/fig1_model_comparison.png)

### 三个核心验证信号

| 信号 | 结果 |
|---|---|
| ours_full_clip > ours_base_clip | ✅ +2.04%，IDM 在 CLIP 特征空间中有效 |
| ours_full_clip > BERT-only 基线 | ✅ +1.41%，多模态融合优于单模态 |
| Incong-Acc ≠ 整体 Acc（CLIP 版） | ✅ 余弦门控正常工作，IDM 区分了不一致样本 |

> **注**：BERT + ViT 版本的 Incong-Acc = 整体 Acc，说明特征空间未对齐时余弦相似度失去判别能力，IDM 门控退化为常数。换用 CLIP 后该问题消失。

---

## 实验迭代过程

本项目经历了 5 轮系统性迭代，每一轮都有明确的技术动机和可测量的结论。

![迭代改进图](results/figures/fig2_iteration_progress.png)

| 版本 | 变化 | 关键结果 | 结论 |
|---|---|---|---|
| **V1** | BERT+ViT，patience=3，batch=32 | ours_full F1=72.31% | 早停过早，融合层未收敛 |
| **V2** | patience=7，batch=64，IDM 投影修复 | ours_full F1=74.52% | 超过 BERT-only 基线，但 IDM 仍不显著 |
| **V3** | 换 CLIP 编码器，**但 Tokenizer 未切换** | F1=53.14%（崩溃）| 多模态系统各组件必须配套 |
| **V4** ⭐ | 修复 CLIPTokenizer，最优配置 | ours_full_clip F1=**75.05%** | 三个验证信号全部出现 |
| **V5** | encoder_lr 过度降低 + label smoothing | F1=72.89%（退步）| 过度调参反而破坏 CLIP 预训练对齐 |

### V3 的关键教训

`train.py` 中 Tokenizer 被硬编码为 `BertTokenizer`，换用 CLIP 编码器后未同步更新。结果：CLIP 文本模型接收到 BERT 词表 ID（0–30522），而 CLIP 词表共 49,408 个 token，两套系统完全不兼容，文本特征变为随机噪声，F1 从 75% 崩溃到 53%。这一案例清楚说明了多模态系统调试的复杂性。

---

## 可视化分析

### 不一致子集分析

![不一致子集](results/figures/fig3_incongruence_analysis.png)

CLIP 版本中，不一致子集（Incong-Acc）与整体准确率出现分离，证明 IDM 真正识别并处理了图文情感不一致样本。

### 混淆矩阵（最优模型，Seed 2222）

![混淆矩阵](results/figures/fig4_confusion_matrix.png)

负面与中性之间的混淆最多，符合 MVSA 数据集已知的标注难点。

### 训练曲线

![训练曲线](results/figures/fig5_training_curves.png)

Epoch 3 处垂直虚线为编码器解冻节点，Loss 随后出现明显下降。CLIP 模型（红色）收敛速度快于 BERT+ViT（蓝色）。

### 特征空间（t-SNE）

![t-SNE](results/figures/fig7_tsne.png)

CLIP 融合特征（左下，红框）的三类聚类清晰度优于 BERT+ViT 融合特征（右下），在特征层面直接解释了性能差距的来源。

### 注意力热力图（Grad-CAM）

![Grad-CAM](results/figures/fig6_gradcam.png)

CLIP 视觉编码器在情感判断中聚焦于语义相关区域（人脸、画面主体），而非随机高亮背景。

---

## 环境配置

```bash
pip install -r requirements.txt
```

主要依赖：`torch==2.1.2+cu121` · `transformers==4.38.2` · `gradio==4.21.0`

---

## 复现说明

> ⚠️ 核心算法（IDM、模型组装、训练循环）不在本仓库中。以下为公开部分的使用说明。

```bash
# 查看所有实验结果汇总
python scripts/summarise_results.py

# 重新生成论文图表（需要 results/ 中的 JSON 文件）
python scripts/make_figures.py
python scripts/make_advanced_figures.py  # 需要模型权重
```

---

## 主要参考文献

1. Niu, T. et al. "Sentiment Analysis on Multi-view Social Data." *MMM 2016.*
2. Devlin, J. et al. "BERT: Pre-training of Deep Bidirectional Transformers." *NAACL 2019.*
3. Dosovitskiy, A. et al. "An Image is Worth 16×16 Words." *ICLR 2021.*
4. Radford, A. et al. "Learning Transferable Visual Models From Natural Language Supervision." *ICML 2021.*
5. Vaswani, A. et al. "Attention Is All You Need." *NeurIPS 2017.*
6. Selvaraju, R. R. et al. "Grad-CAM: Visual Explanations from Deep Networks." *ICCV 2017.*

---

## License

实验结果、配置文件与说明文档遵循 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，允许非商业引用，请注明来源。核心算法实现不开源。
