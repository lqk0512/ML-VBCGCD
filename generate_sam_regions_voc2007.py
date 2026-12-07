#!/usr/bin/env python3
"""
VOC2007 SAM -> DINO region features -> optional old-class linear-head fine-tuning.

Important protocol:
- SAM proposals are generated without VOC labels.
- VOC XML is used after proposal generation for weak labels / image-level targets.
- The optional linear head is trained ONLY on labelled TRAINVAL regions whose class ID
  is in --known_class_ids (default 0..9). Test regions and novel-class labels are never
  used for gradient updates.
- DINO backbone is frozen. "head" fine-tuning does not change DINO features and does
  not replace VB-CGCD's own classifier; it is an auxiliary known-class probe/checkpoint.
- Thresholds for multilabel evaluation are not tuned on test. This script does not tune
  evaluation thresholds at all.

DINO is loaded directly through torch.hub; CutLER is not required.

Outputs:
  features.npy, labels.npy, regions.jsonl, image_labels.json, splits.json
  sam_masks/{split}_{image_id}.npz             packed mask cache + metadata
  [optional] masks/*.png
  dino-vit{small|base}{patch_size}/
      features-dino-vit{small|base}{patch_size}.npy
      labels-dino-vit{small|base}{patch_size}.npy
      test_features-dino-vit{small|base}{patch_size}.npy
      test_labels-dino-vit{small|base}{patch_size}.npy
  head_finetune/head_checkpoint.pt
"""

import argparse
import json
import random
import sys
import time
import traceback
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLASS_TO_ID = {name: i for i, name in enumerate(VOC_CLASSES)}
CACHE_VERSION = 2


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_xml(xml_path: Path):
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        box = obj.find("bndbox")
        if name not in CLASS_TO_ID or box is None:
            continue
        try:
            # VOC XML is 1-based inclusive. Convert to 0-based half-open.
            x1 = float(box.findtext("xmin")) - 1.0
            y1 = float(box.findtext("ymin")) - 1.0
            x2 = float(box.findtext("xmax"))
            y2 = float(box.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append([max(0.0, x1), max(0.0, y1), x2, y2])
        labels.append(CLASS_TO_ID[name])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64)


def box_iou(a, b) -> float:
    x1, y1 = max(float(a[0]), float(b[0])), max(float(a[1]), float(b[1]))
    x2, y2 = min(float(a[2]), float(b[2])), min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    return inter / max(aa + ab - inter, 1e-12)


def mask_bbox(mask: np.ndarray):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def read_ids(split_root: Path, split: str):
    split_file = split_root / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.is_file():
        raise FileNotFoundError(f"Missing split file: {split_file}")
    return [line.strip().split()[0] for line in split_file.read_text().splitlines() if line.strip()]


class DINOFeatureWrapper(nn.Module):
    """Expose frozen DINO patch tokens as [B, C, N], matching this pipeline."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        # Original DINO models return a list of [B, 1 + N, C] token tensors.
        tokens = self.model.get_intermediate_layers(x, n=1)[0]
        patch_tokens = tokens[:, 1:, :]  # exclude CLS token
        return patch_tokens.transpose(1, 2).contiguous()


def load_dino(args, device):
    """Load the original pretrained DINO ViT from torch.hub; no CutLER checkout needed."""
    # The facebookresearch/dino hubconf uses abbreviated names: vits / vitb.
    # CLI values remain the user-friendly "small" / "base".
    hub_arch = {"small": "s", "base": "b"}[args.vit_arch]
    model_name = f"dino_vit{hub_arch}{args.patch_size}"
    feat_dim = 768 if args.vit_arch == "base" else 384
    try:
        model = torch.hub.load("facebookresearch/dino:main", model_name, pretrained=True)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load {model_name} through torch.hub. Ensure internet access is available "
            "for the first download, or that the repository/weights are already cached."
        ) from exc
    backbone = DINOFeatureWrapper(model).eval().to(device)
    for p in backbone.parameters():
        p.requires_grad_(False)

    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    print(f"[DINO] loaded {model_name} directly from facebookresearch/dino; dim={feat_dim}")
    return backbone, to_tensor, feat_dim


def load_sam_generator(args, device):
    try:
        from segment_anything import sam_model_registry, SamAutomaticMaskGenerator
    except ImportError as exc:
        raise ImportError(
            "Missing segment-anything. Install with: "
            "pip install git+https://github.com/facebookresearch/segment-anything.git"
        ) from exc

    checkpoint = Path(args.sam_checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM checkpoint not found: {checkpoint}")
    sam = sam_model_registry[args.sam_model](checkpoint=str(checkpoint))
    sam.to(device=device)
    sam.eval()
    generator = SamAutomaticMaskGenerator(
        model=sam,
        points_per_side=args.points_per_side,
        pred_iou_thresh=args.pred_iou_thresh,
        stability_score_thresh=args.stability_score_thresh,
        box_nms_thresh=args.box_nms_thresh,
        crop_n_layers=args.crop_n_layers,
        min_mask_region_area=args.sam_min_mask_area,
        output_mode="binary_mask",
    )
    return generator


def save_mask_cache(cache_path: Path, masks, boxes_xywh, areas, pred_iou, stability, image_id):
    """Store masks bit-packed; substantially smaller than raw uint8 masks."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if masks.ndim != 3:
        raise ValueError(f"Expected masks [N,H,W], got {masks.shape}")
    n, h, w = masks.shape
    packed = np.packbits(masks.reshape(n, h * w), axis=1) if n else np.zeros((0, (h * w + 7) // 8), np.uint8)
    np.savez_compressed(
        cache_path,
        cache_version=np.asarray(CACHE_VERSION, dtype=np.int32),
        packed_masks=packed,
        num_masks=np.asarray(n, dtype=np.int32),
        height=np.asarray(h, dtype=np.int32),
        width=np.asarray(w, dtype=np.int32),
        boxes_xywh=np.asarray(boxes_xywh, dtype=np.float32).reshape(-1, 4),
        areas=np.asarray(areas, dtype=np.int64),
        predicted_iou=np.asarray(pred_iou, dtype=np.float32),
        stability_score=np.asarray(stability, dtype=np.float32),
        image_id=np.asarray(image_id),
    )


def load_or_generate_masks(generator, image_path: Path, image_id: str, split: str, sam_dir: Path, args):
    """Return masks and metadata from cache, or generate/cache them."""
    sam_dir.mkdir(parents=True, exist_ok=True)
    cache_path = sam_dir / f"{split}_{image_id}.npz"
    if cache_path.exists() and not args.regenerate_masks:
        try:
            with np.load(cache_path, allow_pickle=False) as data:
                if "packed_masks" in data and int(data["cache_version"]) == CACHE_VERSION:
                    n = int(data["num_masks"])
                    h, w = int(data["height"]), int(data["width"])
                    packed = data["packed_masks"]
                    masks = np.unpackbits(packed, axis=1, count=h * w).reshape(n, h, w).astype(bool)
                    return {
                        "masks": masks,
                        "boxes_xywh": data["boxes_xywh"].astype(np.float32),
                        "areas": data["areas"].astype(np.int64),
                        "predicted_iou": data["predicted_iou"].astype(np.float32),
                        "stability_score": data["stability_score"].astype(np.float32),
                    }
                # Compatibility with the earlier un-packed cache format.
                if "masks" in data:
                    masks = data["masks"].astype(bool)
                    return {
                        "masks": masks,
                        "boxes_xywh": data["boxes_xywh"].astype(np.float32),
                        "areas": data["areas"].astype(np.int64),
                        "predicted_iou": data["predicted_iou"].astype(np.float32)
                            if "predicted_iou" in data else np.zeros(len(masks), np.float32),
                        "stability_score": data["stability_score"].astype(np.float32)
                            if "stability_score" in data else np.zeros(len(masks), np.float32),
                    }
        except Exception as exc:
            print(f"[cache-warning] {cache_path}: {exc}; regenerating")

    import cv2
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    annotations = generator.generate(rgb)
    if annotations:
        masks = np.stack([np.asarray(a["segmentation"], dtype=bool) for a in annotations], axis=0)
        # SAM annotation bbox is xywh; keep that form in the cache.
        boxes_xywh = np.asarray([a["bbox"] for a in annotations], dtype=np.float32)
        areas = np.asarray([a.get("area", int(m.sum())) for a, m in zip(annotations, masks)], dtype=np.int64)
        pred_iou = np.asarray([a.get("predicted_iou", 0.0) for a in annotations], dtype=np.float32)
        stability = np.asarray([a.get("stability_score", 0.0) for a in annotations], dtype=np.float32)
    else:
        h, w = rgb.shape[:2]
        masks = np.zeros((0, h, w), dtype=bool)
        boxes_xywh = np.zeros((0, 4), dtype=np.float32)
        areas = np.zeros((0,), dtype=np.int64)
        pred_iou = np.zeros((0,), dtype=np.float32)
        stability = np.zeros((0,), dtype=np.float32)
    save_mask_cache(cache_path, masks, boxes_xywh, areas, pred_iou, stability, image_id)
    return {
        "masks": masks,
        "boxes_xywh": boxes_xywh,
        "areas": areas,
        "predicted_iou": pred_iou,
        "stability_score": stability,
    }


def xywh_to_xyxy(box):
    x, y, w, h = map(float, box)
    return [x, y, x + w, y + h]


def mask_iou_and_containment(mask_a: np.ndarray, mask_b: np.ndarray):
    inter = int(np.logical_and(mask_a, mask_b).sum())
    if inter == 0:
        return 0.0, 0.0
    area_a = int(mask_a.sum())
    area_b = int(mask_b.sum())
    union = area_a + area_b - inter
    iou = inter / max(union, 1)
    containment = inter / max(min(area_a, area_b), 1)
    return iou, containment


def deduplicate_and_rank(masks, boxes_xywh, areas, pred_iou, stability, args):
    """
    Quality-ranked greedy deduplication. A candidate is removed only if it is strongly
    redundant with a higher-ranked mask by mask IoU or containment. This is a heuristic,
    not semantic object identity; retain thresholds configurable for ablations.
    """
    n = len(masks)
    if n == 0:
        return []
    h, w = masks.shape[1:]
    image_area = h * w
    quality = np.clip(pred_iou, 0, 1) * np.clip(stability, 0, 1)
    # Slight preference against tiny fragments; avoid making quality depend too heavily on size.
    area_ratio = np.asarray(areas, dtype=np.float64) / max(image_area, 1)
    quality = quality * np.sqrt(np.clip(area_ratio / max(args.reference_area_ratio, 1e-6), 0.05, 1.0))
    candidates = []
    for i in range(n):
        area = int(areas[i]) if i < len(areas) else int(masks[i].sum())
        ratio = area / max(image_area, 1)
        if area < args.min_mask_area or ratio > args.max_mask_area_ratio:
            continue
        if not masks[i].any():
            continue
        candidates.append(i)
    candidates.sort(key=lambda i: float(quality[i]), reverse=True)

    kept = []
    for idx in candidates:
        box = xywh_to_xyxy(boxes_xywh[idx])
        duplicate = False
        for prev_idx in kept:
            prev_box = xywh_to_xyxy(boxes_xywh[prev_idx])
            bbox_iou = box_iou(box, prev_box)
            # A nested part mask can have low bbox IoU but high containment. Use
            # bbox containment as a second prefilter so such pairs are not skipped.
            x1, y1 = max(box[0], prev_box[0]), max(box[1], prev_box[1])
            x2, y2 = min(box[2], prev_box[2]), min(box[3], prev_box[3])
            inter_box = max(0.0, x2 - x1) * max(0.0, y2 - y1)
            area_box_a = max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
            area_box_b = max(0.0, prev_box[2] - prev_box[0]) * max(0.0, prev_box[3] - prev_box[1])
            bbox_containment = inter_box / max(min(area_box_a, area_box_b), 1e-12)
            if bbox_iou < args.dedup_bbox_iou_prefilter and bbox_containment < args.dedup_containment:
                continue
            miou, containment = mask_iou_and_containment(masks[idx], masks[prev_idx])
            if miou >= args.dedup_mask_iou or containment >= args.dedup_containment:
                duplicate = True
                break
        if not duplicate:
            kept.append(idx)
        if len(kept) >= args.max_masks_per_image:
            break
    return kept


def extract_patch_grid(backbone, tensor, feat_dim):
    with torch.no_grad():
        output = backbone(tensor)
    # CutLER's wrapper commonly returns [B,C,N]; handle [C,N] and [B,N,C] too.
    if isinstance(output, (tuple, list)):
        output = output[0]
    if output.ndim == 3:
        output = output[0]
    if output.ndim != 2:
        raise ValueError(f"Unexpected DINO output shape: {tuple(output.shape)}")
    if output.shape[0] == feat_dim:
        channels_first = output
    elif output.shape[1] == feat_dim:
        channels_first = output.transpose(0, 1)
    else:
        raise ValueError(f"Cannot identify feature dimension {feat_dim} in output {tuple(output.shape)}")
    num_patches = int(channels_first.shape[1])
    grid_h = grid_w = int(round(num_patches ** 0.5))
    if grid_h * grid_w != num_patches:
        raise ValueError(
            f"DINO returned {num_patches} patch tokens, not a square grid. "
            "Check --fixed_size and --patch_size."
        )
    return channels_first.reshape(feat_dim, grid_h, grid_w)


def atomic_torch_save(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def train_known_class_head(X, y, trainval_indices, args, device, output_dir):
    """
    Optional linear probe/head fine-tuning on labelled TRAINVAL region features only.
    A deterministic train/holdout split is formed inside TRAINVAL for checkpoint selection.
    Novel classes, unmatched regions, and all test regions are excluded from optimizer steps.
    """
    if not args.finetune_head:
        print("[head] disabled")
        return
    known_ids = sorted(set(args.known_class_ids))
    if not known_ids or any(c < 0 or c >= len(VOC_CLASSES) for c in known_ids):
        raise ValueError(f"Invalid --known_class_ids: {known_ids}")
    known_set = set(known_ids)
    idx = np.asarray(trainval_indices, dtype=np.int64)
    eligible = idx[np.isin(y[idx], known_ids)]
    if len(eligible) < 2:
        raise RuntimeError(
            f"Not enough labelled TRAINVAL regions from known classes {known_ids}: {len(eligible)}"
        )

    rng = np.random.default_rng(args.seed)
    shuffled = eligible.copy()
    rng.shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * args.head_val_fraction)))
    n_val = min(n_val, len(shuffled) - 1)
    val_idx = shuffled[:n_val]
    train_idx = shuffled[n_val:]

    # Map original VOC IDs to contiguous head outputs.
    id_to_local = {class_id: i for i, class_id in enumerate(known_ids)}
    y_train = np.asarray([id_to_local[int(y[i])] for i in train_idx], dtype=np.int64)
    y_val = np.asarray([id_to_local[int(y[i])] for i in val_idx], dtype=np.int64)
    X_train = torch.from_numpy(np.asarray(X[train_idx], dtype=np.float32))
    X_val = torch.from_numpy(np.asarray(X[val_idx], dtype=np.float32))
    ty_train = torch.from_numpy(y_train)
    ty_val = torch.from_numpy(y_val)

    train_loader = DataLoader(
        TensorDataset(X_train, ty_train), batch_size=args.head_batch_size,
        shuffle=True, num_workers=0, drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(X_val, ty_val), batch_size=args.head_batch_size,
        shuffle=False, num_workers=0,
    )

    head_dir = output_dir / "head_finetune"
    ckpt_path = head_dir / "head_checkpoint.pt"
    head_dir.mkdir(parents=True, exist_ok=True)
    head = nn.Linear(X.shape[1], len(known_ids)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.head_weight_decay)
    start_epoch, best_val_acc = 0, -1.0

    if args.resume_head and ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location=device)
        if state.get("known_class_ids") != known_ids or state.get("feature_dim") != X.shape[1]:
            raise ValueError("Head checkpoint configuration differs from current known classes / feature dimension.")
        head.load_state_dict(state["head_state_dict"])
        if "optimizer_state_dict" in state:
            optimizer.load_state_dict(state["optimizer_state_dict"])
        start_epoch = int(state.get("epoch", 0))
        best_val_acc = float(state.get("best_val_acc", -1.0))
        print(f"[head] resumed from epoch={start_epoch}, best_val_acc={best_val_acc:.4f}")
    elif args.resume_head:
        print(f"[head] --resume_head set but no checkpoint found at {ckpt_path}; starting fresh")

    criterion = nn.CrossEntropyLoss()
    for epoch in range(start_epoch, args.head_epochs):
        head.train()
        total_loss, total_n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(xb)
            total_n += len(xb)

        head.eval()
        correct, count = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                logits = head(xb.to(device))
                pred = logits.argmax(dim=1).cpu()
                correct += int((pred == yb).sum())
                count += len(yb)
        val_acc = correct / max(count, 1)
        print(
            f"[head] epoch {epoch + 1}/{args.head_epochs} "
            f"loss={total_loss / max(total_n, 1):.4f} val_acc={val_acc:.4f}"
        )
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
        else:
            best_state = None
        # Save the latest state every epoch so interrupted training can resume.
        atomic_torch_save({
            "epoch": epoch + 1,
            "head_state_dict": head.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_val_acc": max(best_val_acc, val_acc),
            "known_class_ids": known_ids,
            "id_to_local": id_to_local,
            "feature_dim": int(X.shape[1]),
            "class_names": [VOC_CLASSES[c] for c in known_ids],
            "config": {
                "head_lr": args.head_lr,
                "head_weight_decay": args.head_weight_decay,
                "head_val_fraction": args.head_val_fraction,
                "seed": args.seed,
            },
        }, ckpt_path)
        if best_state is not None:
            torch.save({
                "head_state_dict": best_state,
                "known_class_ids": known_ids,
                "id_to_local": id_to_local,
                "feature_dim": int(X.shape[1]),
                "class_names": [VOC_CLASSES[c] for c in known_ids],
                "best_val_acc": best_val_acc,
            }, head_dir / "head_best.pt")

    print(f"[head] checkpoint: {ckpt_path}")
    print(f"[head] best checkpoint: {head_dir / 'head_best.pt'}")
    print(
        "[head] This is an auxiliary linear probe. DINO features and the VB-CGCD model "
        "are unchanged; this checkpoint is not automatically substituted for VB-CGCD's classifier."
    )


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--voc_trainval_root", required=True)
    ap.add_argument("--voc_test_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--sam_checkpoint", required=True)
    ap.add_argument("--sam_model", choices=["vit_b", "vit_l", "vit_h"], default="vit_b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--vit_arch", choices=["base", "small"], default="small")
    ap.add_argument("--patch_size", type=int, choices=[8, 16], default=16)
    ap.add_argument("--fixed_size", type=int, default=480)

    ap.add_argument("--region_iou_threshold", type=float, default=0.3)
    ap.add_argument("--min_mask_area", type=int, default=200)
    ap.add_argument("--max_mask_area_ratio", type=float, default=0.95)
    ap.add_argument("--max_images", type=int, default=0,
                    help="Debug only; first N images of each split; 0 means all")
    ap.add_argument("--points_per_side", type=int, default=16)
    ap.add_argument("--pred_iou_thresh", type=float, default=0.88)
    ap.add_argument("--stability_score_thresh", type=float, default=0.95)
    ap.add_argument("--box_nms_thresh", type=float, default=0.7)
    ap.add_argument("--crop_n_layers", type=int, default=0)
    ap.add_argument("--sam_min_mask_area", type=int, default=100)
    ap.add_argument("--max_masks_per_image", type=int, default=30)
    ap.add_argument("--max_mask_area_ratio_unused", type=float, default=None,
                    help=argparse.SUPPRESS)
    ap.add_argument("--reference_area_ratio", type=float, default=0.02)
    ap.add_argument("--dedup_bbox_iou_prefilter", type=float, default=0.10)
    ap.add_argument("--dedup_mask_iou", type=float, default=0.85)
    ap.add_argument("--dedup_containment", type=float, default=0.97)
    ap.add_argument("--regenerate_masks", action="store_true")
    ap.add_argument("--skip_mask_pngs", action="store_true")
    ap.add_argument("--overwrite_mask_pngs", action="store_true")

    # Optional supervised known-class head training. DINO backbone remains frozen.
    ap.add_argument("--finetune_head", action="store_true",
                    help="Train an auxiliary linear head on known-class TRAINVAL regions only")
    ap.add_argument("--known_class_ids", type=int, nargs="+", default=list(range(10)),
                    help="VOC class IDs used for supervised head fine-tuning (default: 0..9)")
    ap.add_argument("--head_epochs", type=int, default=10)
    ap.add_argument("--head_batch_size", type=int, default=256)
    ap.add_argument("--head_lr", type=float, default=1e-3)
    ap.add_argument("--head_weight_decay", type=float, default=1e-4)
    ap.add_argument("--head_val_fraction", type=float, default=0.15)
    ap.add_argument("--resume_head", action="store_true",
                    help="Resume auxiliary head optimizer/model state from head_checkpoint.pt")
    return ap.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    if args.max_masks_per_image < 1:
        raise ValueError("--max_masks_per_image must be >= 1")
    if not (0.0 <= args.max_mask_area_ratio <= 1.0):
        raise ValueError("--max_mask_area_ratio must be in [0,1]")
    if not (0.0 < args.head_val_fraction < 1.0):
        raise ValueError("--head_val_fraction must be between 0 and 1")

    trainval_root = Path(args.voc_trainval_root).resolve()
    test_root = Path(args.voc_test_root).resolve()
    out_root = Path(args.output_dir).resolve()
    sam_dir = out_root / "sam_masks"
    mask_out = out_root / "masks"
    if not args.skip_mask_pngs:
        mask_out.mkdir(parents=True, exist_ok=True)

    for root in (trainval_root, test_root):
        for subdir in ("JPEGImages", "Annotations", "ImageSets/Main"):
            if not (root / subdir).is_dir():
                raise FileNotFoundError(f"Missing directory: {root / subdir}")
    out_root.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn("CUDA requested but unavailable; falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    print(f"[config] device={device}; known_class_ids={args.known_class_ids}")
    print(f"[config] SAM points_per_side={args.points_per_side}; max_masks_per_image={args.max_masks_per_image}")
    print(f"[config] skip_mask_pngs={args.skip_mask_pngs}; finetune_head={args.finetune_head}")

    sam_generator = load_sam_generator(args, device)
    backbone, to_tensor, feat_dim = load_dino(args, device)

    image_records, feature_rows, labels_rows = [], [], []
    image_labels = {}
    split_indices = {"trainval": [], "test": []}
    global_idx = 0

    for split, split_root in (("trainval", trainval_root), ("test", test_root)):
        ids = read_ids(split_root, split)
        if args.max_images:
            ids = ids[:args.max_images]
        split_start = time.time()
        split_count = 0
        print(f"[{split}] starting {len(ids)} images")

        for n, image_id in enumerate(ids, 1):
            image_path = split_root / "JPEGImages" / f"{image_id}.jpg"
            xml_path = split_root / "Annotations" / f"{image_id}.xml"
            if not image_path.exists() or not xml_path.exists():
                print(f"[skip] missing image/XML for {split}/{image_id}")
                continue
            try:
                image = Image.open(image_path).convert("RGB")
                orig_w, orig_h = image.size
                gt_boxes, gt_labels = read_xml(xml_path)
                image_labels[f"{split}/{image_id}"] = sorted(set(map(int, gt_labels.tolist())))

                sam_data = load_or_generate_masks(
                    sam_generator, image_path, image_id, split, sam_dir, args
                )
                sam_masks = sam_data["masks"]
                if sam_masks.ndim == 2:
                    sam_masks = sam_masks[None, ...]
                if sam_masks.ndim != 3:
                    raise ValueError(f"Expected SAM masks [N,H,W], got {sam_masks.shape}")
                if sam_masks.shape[1:] != (orig_h, orig_w):
                    raise ValueError(
                        f"Cached/generated mask size {sam_masks.shape[1:]} != image {(orig_h, orig_w)}"
                    )

                kept = deduplicate_and_rank(
                    sam_masks, sam_data["boxes_xywh"], sam_data["areas"],
                    sam_data["predicted_iou"], sam_data["stability_score"], args,
                )

                square = image.resize((args.fixed_size, args.fixed_size), Image.Resampling.LANCZOS)
                tensor = to_tensor(square).unsqueeze(0).to(device)
                patch_grid = extract_patch_grid(backbone, tensor, feat_dim)
                grid_h, grid_w = int(patch_grid.shape[1]), int(patch_grid.shape[2])

                for mask_i in kept:
                    try:
                        raw_mask = np.asarray(sam_masks[mask_i], dtype=bool)
                        bbox = mask_bbox(raw_mask)
                        if bbox is None:
                            continue
                        patch_mask = np.asarray(
                            Image.fromarray(raw_mask.astype(np.uint8) * 255).resize(
                                (grid_w, grid_h), Image.Resampling.NEAREST
                            )
                        ) > 0
                        if not patch_mask.any():
                            continue
                        fm = torch.from_numpy(np.ascontiguousarray(patch_mask)).to(patch_grid.device)
                        vector = patch_grid[:, fm].mean(dim=1).detach().float().cpu().numpy()
                        if vector.shape != (feat_dim,) or not np.isfinite(vector).all():
                            continue

                        ious = np.asarray([box_iou(bbox, b) for b in gt_boxes], dtype=np.float32)
                        overlaps = np.where(ious >= args.region_iou_threshold)[0].tolist()
                        if len(ious) and float(ious.max()) >= args.region_iou_threshold:
                            weak_label = int(gt_labels[int(ious.argmax())])
                        else:
                            weak_label = -1

                        region_id = f"{image_id}_r{mask_i}"
                        mask_rel = None
                        if not args.skip_mask_pngs:
                            mask_rel = f"masks/{split}_{region_id}.png"
                            mask_path = out_root / mask_rel
                            if args.overwrite_mask_pngs or not mask_path.exists():
                                Image.fromarray(raw_mask.astype(np.uint8) * 255).save(mask_path)

                        pred_iou = float(sam_data["predicted_iou"][mask_i])
                        stability = float(sam_data["stability_score"][mask_i])
                        image_records.append({
                            "region_id": region_id,
                            "image_id": image_id,
                            "split": split,
                            "mask_path": mask_rel,
                            "bbox": [round(float(v), 3) for v in bbox],
                            "feature_index": global_idx,
                            "label": weak_label,
                            "overlap_labels": sorted(set(int(gt_labels[j]) for j in overlaps)),
                            "mask_area_ratio": float(raw_mask.mean()),
                            "sam_predicted_iou": pred_iou,
                            "sam_stability_score": stability,
                            "sam_npz": f"sam_masks/{split}_{image_id}.npz",
                            "sam_mask_index": int(mask_i),
                        })
                        feature_rows.append(vector)
                        labels_rows.append(weak_label)
                        split_indices[split].append(global_idx)
                        global_idx += 1
                        split_count += 1
                    except Exception as exc:
                        print(f"[warn] {split}/{image_id} mask {mask_i} skipped: {type(exc).__name__}: {exc}")
                        traceback.print_exc()

                if n % 25 == 0 or n == len(ids):
                    elapsed = time.time() - split_start
                    rate = elapsed / max(n, 1)
                    eta = rate * max(len(ids) - n, 0)
                    print(
                        f"[{split}] {n}/{len(ids)} images | regions={split_count} "
                        f"| elapsed={elapsed/60:.1f}m | ETA={eta/60:.1f}m"
                    )
            except Exception as exc:
                print(f"[warn] image {split}/{image_id} skipped: {type(exc).__name__}: {exc}")
                traceback.print_exc()

        print(f"[{split}] done: {split_count} regions from {len(ids)} listed images")

    if not feature_rows:
        raise RuntimeError("No region features produced; check dataset paths, SAM, and DINO setup.")

    X = np.asarray(feature_rows, dtype=np.float32)
    y = np.asarray(labels_rows, dtype=np.int64)
    np.save(out_root / "features.npy", X)
    np.save(out_root / "labels.npy", y)
    with (out_root / "regions.jsonl").open("w") as f:
        for row in image_records:
            f.write(json.dumps(row) + "\n")
    (out_root / "image_labels.json").write_text(json.dumps(image_labels, indent=2))
    (out_root / "splits.json").write_text(json.dumps({
        "class_names": VOC_CLASSES,
        "trainval_indices": split_indices["trainval"],
        "test_indices": split_indices["test"],
        "feature_dim": int(X.shape[1]),
        "num_regions": int(len(X)),
        "num_trainval_regions": len(split_indices["trainval"]),
        "num_test_regions": len(split_indices["test"]),
        "known_class_ids_for_optional_head": args.known_class_ids,
        "label_note": (
            "Region labels are weak labels assigned by VOC XML bbox IoU after SAM; "
            "-1 means unmatched. SAM proposals are generated without XML labels. "
            "Optional head training uses only labelled trainval regions in known_class_ids."
        ),
    }, indent=2))

    # Legacy VB-CGCD IncrementalLoader naming convention: labelled regions only.
    legacy_name = f"dino-vit{args.vit_arch}{args.patch_size}"
    legacy = out_root / legacy_name
    legacy.mkdir(exist_ok=True)
    for split in ("trainval", "test"):
        idx = np.asarray(split_indices[split], dtype=np.int64)
        valid = idx[y[idx] >= 0]
        prefix = "" if split == "trainval" else "test_"
        np.save(legacy / f"{prefix}features-{legacy_name}.npy", X[valid])
        np.save(legacy / f"{prefix}labels-{legacy_name}.npy", y[valid])

    print(f"[save] regions={len(X)}, feature_dim={X.shape[1]} -> {out_root}")
    print(f"[save] labelled={(y >= 0).sum()}, unmatched={(y < 0).sum()}")
    print(f"[save] SAM cache -> {sam_dir}")

    # Fine-tune the optional auxiliary linear head after extraction. Only TRAINVAL + known labels.
    train_known_class_head(
        X=X,
        y=y,
        trainval_indices=split_indices["trainval"],
        args=args,
        device=device,
        output_dir=out_root,
    )


if __name__ == "__main__":
    main()
