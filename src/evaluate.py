import logging

import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

logger = logging.getLogger(__name__)

INCONGRUENCE_THRESHOLD = 0.3


@torch.no_grad()
def evaluate(
    model,
    loader,
    device: torch.device,
    compute_incongruence: bool = False,
) -> dict:
    """
    Run the model on a DataLoader and return a metrics dict.

    Incongruence subset uses IDM's projected cosine similarity when available
    (model.idm.get_similarity), falling back to raw feature cosine similarity.
    This ensures the threshold is applied in the correct feature space.
    """
    model.eval()

    all_preds:   list[int]   = []
    all_labels:  list[int]   = []
    all_cos_sims: list[float] = []
    has_modal_feats = True

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        pixel_values   = batch["pixel_values"].to(device)
        labels         = batch["label"].tolist()

        logits = model(input_ids, attention_mask, pixel_values)
        preds  = logits.argmax(dim=-1).cpu().tolist()

        all_preds.extend(preds)
        all_labels.extend(labels)

        if compute_incongruence and has_modal_feats:
            if model.text_feat is not None and model.image_feat is not None:
                t = model.text_feat.detach()
                v = model.image_feat.detach()

                # Prefer IDM-projected similarity (properly aligned space)
                if hasattr(model, "idm"):
                    cos = model.idm.get_similarity(t, v).cpu().tolist()
                else:
                    cos = F.cosine_similarity(t, v, dim=-1).cpu().tolist()

                all_cos_sims.extend(cos)
            else:
                has_modal_feats = False

    # ── main metrics ──────────────────────────────────────────────────────────
    acc    = accuracy_score(all_labels, all_preds)
    f1_w   = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    f1_mac = f1_score(all_labels, all_preds, average="macro",    zero_division=0)
    f1_cls = f1_score(all_labels, all_preds, average=None,       zero_division=0).tolist()
    cm     = confusion_matrix(all_labels, all_preds, labels=[0, 1, 2]).tolist()

    # ── incongruence subset ───────────────────────────────────────────────────
    incong_acc: float | None = None
    if compute_incongruence and has_modal_feats and all_cos_sims:
        incong_idx = [i for i, s in enumerate(all_cos_sims) if s < INCONGRUENCE_THRESHOLD]
        if incong_idx:
            i_preds  = [all_preds[i]  for i in incong_idx]
            i_labels = [all_labels[i] for i in incong_idx]
            incong_acc = accuracy_score(i_labels, i_preds)
            logger.info(
                "Incongruence subset: %d / %d samples (proj_sim < %.1f) | acc=%.4f",
                len(incong_idx), len(all_preds), INCONGRUENCE_THRESHOLD, incong_acc,
            )
        else:
            logger.info(
                "No incongruent samples found with proj_sim < %.1f "
                "(all pairs are congruent — CLIP features well-aligned).",
                INCONGRUENCE_THRESHOLD,
            )

    return {
        "accuracy":                    acc,
        "f1_weighted":                 f1_w,
        "f1_macro":                    f1_mac,
        "f1_per_class":                f1_cls,
        "confusion_matrix":            cm,
        "incongruence_subset_accuracy": incong_acc,
    }
