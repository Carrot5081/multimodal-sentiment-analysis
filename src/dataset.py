import json
import logging
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Image transforms
# ─────────────────────────────────────────────────────────────────────────────

# Standard ImageNet normalisation (BERT + ViT pipeline)
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])

val_test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=_IMAGENET_MEAN, std=_IMAGENET_STD),
])

# CLIP-specific normalisation (different from ImageNet)
_CLIP_MEAN = [0.48145466, 0.4578275,  0.40821073]
_CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

clip_train_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.RandomCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])

clip_val_test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
])


def get_transforms(use_clip: bool) -> tuple:
    """Return (train_transform, val_test_transform) for the chosen backend."""
    if use_clip:
        return clip_train_transform, clip_val_test_transform
    return train_transform, val_test_transform


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class MVSADataset(Dataset):
    """
    Loads MVSA image-text pairs from a JSON split file.

    Supports both BERT (BertTokenizer, max_length=128) and
    CLIP (CLIPTokenizer, max_length=77) tokenisers transparently.
    """

    def __init__(
        self,
        json_path,
        image_root,
        tokenizer,
        transform,
        max_length: int = 128,
        project_root=None,
    ) -> None:
        self.image_root   = Path(image_root)
        self.tokenizer    = tokenizer
        self.transform    = transform
        self.max_length   = max_length
        self.project_root = Path(project_root) if project_root else None

        with open(json_path, encoding="utf-8") as f:
            self.records = json.load(f)

        logger.info("Loaded %d records from %s", len(self.records), json_path)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]

        # ── image ─────────────────────────────────────────────────────────────
        img_path = (
            self.project_root / rec["image_path"]
            if self.project_root else
            self.image_root / Path(rec["image_path"]).name
        )
        try:
            image = Image.open(img_path).convert("RGB")
        except (FileNotFoundError, OSError) as e:
            raise FileNotFoundError(f"Image not found: {img_path}") from e

        pixel_values = self.transform(image)

        # ── text ──────────────────────────────────────────────────────────────
        encoding = self.tokenizer(
            rec["text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids      = encoding["input_ids"].squeeze(0)
        attention_mask = encoding["attention_mask"].squeeze(0)

        return {
            "input_ids":      input_ids,
            "attention_mask": attention_mask,
            "pixel_values":   pixel_values,
            "label":          rec["label"],
            "id":             rec["id"],
        }

    def get_labels(self) -> list[int]:
        return [r["label"] for r in self.records]


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloader(dataset, batch_size, shuffle, num_workers=2, pin_memory=True):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        num_workers=num_workers, pin_memory=pin_memory, drop_last=False,
    )


def build_dataloaders(cfg: dict, tokenizer, project_root: Path) -> tuple:
    """
    Build train / val / test DataLoaders.
    Automatically selects CLIP or ImageNet image transforms from cfg.
    Returns (train_loader, val_loader, test_loader, train_dataset).
    """
    data_cfg    = cfg["data"]
    model_cfg   = cfg.get("model", {})
    use_clip    = model_cfg.get("use_clip", False)
    batch_size  = data_cfg["batch_size"]
    num_workers = data_cfg.get("num_workers", 2)
    max_length  = data_cfg.get("max_length", 77 if use_clip else 128)
    image_root  = project_root / data_cfg["image_root"]

    tr_transform, vt_transform = get_transforms(use_clip)

    def _make(json_key, transform, shuffle):
        ds = MVSADataset(
            json_path=project_root / data_cfg[json_key],
            image_root=image_root,
            tokenizer=tokenizer,
            transform=transform,
            max_length=max_length,
            project_root=project_root,
        )
        return ds, build_dataloader(ds, batch_size, shuffle, num_workers)

    train_ds, train_loader = _make("train_json", tr_transform, shuffle=True)
    _,        val_loader   = _make("val_json",   vt_transform, shuffle=False)
    _,        test_loader  = _make("test_json",  vt_transform, shuffle=False)

    return train_loader, val_loader, test_loader, train_ds
