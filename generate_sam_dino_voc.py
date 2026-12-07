#!/usr/bin/env python3
"""Generate SAM masks and aggregate them into DINO region features for VOC2007.

SAM proposals are generated without VOC labels. VOC XML is used only after
proposal generation to assign weak region labels using bounding-box IoU.

Outputs:
  features.npy, labels.npy, regions.jsonl, image_labels.json, splits.json
  masks/*.png
  dino-vit{arch}{patch}/features-dino-vit{arch}{patch}.npy
  dino-vit{arch}{patch}/labels-dino-vit{arch}{patch}.npy
  dino-vit{arch}{patch}/test_features-dino-vit{arch}{patch}.npy
  dino-vit{arch}{patch}/test_labels-dino-vit{arch}{patch}.npy
"""
import argparse
import json
import sys
import traceback
import warnings
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch
from torchvision import transforms

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLASS_TO_ID = {name: i for i, name in enumerate(VOC_CLASSES)}


def read_xml(xml_path):
    root = ET.parse(xml_path).getroot()
    boxes, labels = [], []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        box = obj.find("bndbox")
        if name not in CLASS_TO_ID or box is None:
            continue
        try:
            # VOC XML coordinates are 1-based inclusive; convert to 0-based half-open.
            x1 = float(box.findtext("xmin")) - 1.0
            y1 = float(box.findtext("ymin")) - 1.0
            x2 = float(box.findtext("xmax"))
            y2 = float(box.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        boxes.append([max(0.0, x1), max(0.0, y1), x2, y2])
        labels.append(CLASS_TO_ID[name])
    return np.asarray(boxes, dtype=np.float32).reshape(-1, 4), np.asarray(labels, dtype=np.int64)


def box_iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-12)


def mask_bbox(mask):
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def read_ids(split_root, split):
    split_file = split_root / "ImageSets" / "Main" / f"{split}.txt"
    if not split_file.exists():
        raise FileNotFoundError(f"Missing split file: {split_file}")
    return [line.strip().split()[0] for line in split_file.read_text().splitlines() if line.strip()]


def load_dino(args, device):
    """Load CutLER's DINO wrapper for feature extraction; MaskCut is not called."""
    root = Path(args.cutler_root).resolve()
    maskcut_dir = root / "maskcut"
    if not (maskcut_dir / "dino.py").exists():
        raise FileNotFoundError(
            f"Cannot find {maskcut_dir / 'dino.py'}. "
            "Pass --cutler_root to the facebookresearch/CutLER checkout."
        )
    sys.path.insert(0, str(maskcut_dir))
    sys.path.insert(0, str(root / "third_party"))
    import dino

    if args.vit_arch == "base":
        feat_dim = 768
        default_url = (
            "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth"
            if args.patch_size == 8 else
            "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
        )
    else:
        feat_dim = 384
        default_url = (
            "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth"
            if args.patch_size == 8 else
            "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth"
        )
    weights = args.pretrain_path or default_url
    backbone = dino.ViTFeat(weights, feat_dim, args.vit_arch, args.vit_feat, args.patch_size)
    backbone.eval().to(device)
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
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
        raise FileNotFoundError(
            f"SAM checkpoint not found: {checkpoint}\n"
            "Download sam_vit_b_01ec64.pth from "
            "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        )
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


def load_or_generate_masks(generator, image_path, image_id, split, sam_dir, args):
    """Read cached SAM .npz or generate and cache masks for this image."""
    sam_dir.mkdir(parents=True, exist_ok=True)
    # Include split to avoid collisions between trainval and test IDs.
    cache_path = sam_dir / f"{split}_{image_id}.npz"
    if cache_path.exists() and not args.regenerate_masks:
        with np.load(cache_path, allow_pickle=False) as data:
            return data["masks"]

    from segment_anything.utils.amg import rle_to_mask  # import verifies SAM utility availability
    import cv2

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    annotations = generator.generate(rgb)
    if annotations:
        masks = np.stack([np.asarray(a["segmentation"], dtype=np.uint8) for a in annotations], axis=0)
        boxes = np.asarray([a["bbox"] for a in annotations], dtype=np.float32)
        areas = np.asarray([a["area"] for a in annotations], dtype=np.int64)
        pred_iou = np.asarray([a.get("predicted_iou", 0.0) for a in annotations], dtype=np.float32)
        stability = np.asarray([a.get("stability_score", 0.0) for a in annotations], dtype=np.float32)
    else:
        h, w = rgb.shape[:2]
        masks = np.zeros((0, h, w), dtype=np.uint8)
        boxes = np.zeros((0, 4), dtype=np.float32)
        areas = np.zeros((0,), dtype=np.int64)
        pred_iou = np.zeros((0,), dtype=np.float32)
        stability = np.zeros((0,), dtype=np.float32)

    np.savez_compressed(
        cache_path, masks=masks, boxes_xywh=boxes, areas=areas,
        predicted_iou=pred_iou, stability_score=stability,
        image_id=np.asarray(image_id), height=np.asarray(masks.shape[1] if masks.ndim == 3 else rgb.shape[0]),
        width=np.asarray(masks.shape[2] if masks.ndim == 3 else rgb.shape[1]),
    )
    print(f"[SAM] {split}/{image_id}: {len(masks)} masks -> {cache_path.name}")
    return masks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--voc_trainval_root", required=True)
    ap.add_argument("--voc_test_root", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--cutler_root", required=True,
                     help="CutLER checkout, used for its DINO wrapper only")
    ap.add_argument("--sam_checkpoint", required=True,
                    help="Path to SAM checkpoint, e.g. checkpoints/sam_vit_b_01ec64.pth")
    ap.add_argument("--sam_model", choices=["vit_b", "vit_l", "vit_h"], default="vit_b")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vit_arch", choices=["base", "small"], default="small")
    ap.add_argument("--vit_feat", choices=["k", "q", "v", "kqv"], default="k")
    ap.add_argument("--patch_size", type=int, choices=[8, 16], default=16)
    ap.add_argument("--fixed_size", type=int, default=480)
    ap.add_argument("--pretrain_path", default=None)
    ap.add_argument("--region_iou_threshold", type=float, default=0.3)
    ap.add_argument("--min_mask_area", type=int, default=16,
                    help="Skip masks with fewer than this many original-image pixels")
    ap.add_argument("--max_images", type=int, default=0,
                    help="Debug only; process first N images of each split; 0 means all")
    ap.add_argument("--points_per_side", type=int, default=32)
    ap.add_argument("--pred_iou_thresh", type=float, default=0.88)
    ap.add_argument("--stability_score_thresh", type=float, default=0.95)
    ap.add_argument("--box_nms_thresh", type=float, default=0.7)
    ap.add_argument("--crop_n_layers", type=int, default=0)
    ap.add_argument("--sam_min_mask_area", type=int, default=100)
    ap.add_argument("--regenerate_masks", action="store_true",
                    help="Ignore cached SAM masks and generate them again")
    ap.add_argument("--overwrite_mask_pngs", action="store_true")
    args = ap.parse_args()

    trainval_root = Path(args.voc_trainval_root).resolve()
    test_root = Path(args.voc_test_root).resolve()
    out_root = Path(args.output_dir).resolve()
    sam_dir = out_root / "sam_masks"
    mask_out = out_root / "masks"
    mask_out.mkdir(parents=True, exist_ok=True)

    for root in (trainval_root, test_root):
        for subdir in ("JPEGImages", "Annotations", "ImageSets/Main"):
            if not (root / subdir).is_dir():
                raise FileNotFoundError(f"Missing directory: {root / subdir}")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if str(device) != args.device:
        warnings.warn(f"Requested {args.device}, CUDA unavailable; using CPU")

    # Initialize both models once; SAM produces proposals, DINO embeds them.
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
        split_count = 0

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

                # Generate SAM masks on original-resolution RGB image; cache to resume safely.
                sam_masks = load_or_generate_masks(
                    sam_generator, image_path, image_id, split, sam_dir, args
                )
                if sam_masks.ndim == 2:
                    sam_masks = sam_masks[None, ...]
                if sam_masks.ndim != 3:
                    raise ValueError(f"Expected SAM masks [N,H,W], got {sam_masks.shape}")

                # DINO preprocessing and patch feature grid.
                square = image.resize((args.fixed_size, args.fixed_size), Image.Resampling.LANCZOS)
                tensor = to_tensor(square).unsqueeze(0).to(device)
                with torch.no_grad():
                    patch_features = backbone(tensor)[0]
                if patch_features.ndim == 3:
                    patch_features = patch_features[0]
                num_patches = int(patch_features.shape[-1])
                grid_h = grid_w = int(round(num_patches ** 0.5))
                if grid_h * grid_w != num_patches:
                    raise ValueError(
                        f"DINO returned {num_patches} patch tokens, not a square grid. "
                        "Check fixed_size, patch_size, and CutLER DINO wrapper."
                    )
                if patch_features.shape[0] != feat_dim:
                    raise ValueError(
                        f"Expected feature dimension {feat_dim}, got {patch_features.shape[0]}"
                    )
                patch_grid = patch_features.reshape(feat_dim, grid_h, grid_w)

                for mask_i, raw_mask in enumerate(sam_masks):
                    try:
                        raw_mask = np.asarray(raw_mask, dtype=bool)
                        if raw_mask.shape != (orig_h, orig_w):
                            raw_mask = np.asarray(
                                Image.fromarray(raw_mask.astype(np.uint8) * 255).resize(
                                    (orig_w, orig_h), Image.Resampling.NEAREST
                                )
                            ) > 0
                        if int(raw_mask.sum()) < args.min_mask_area:
                            continue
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
                        mask_rel = f"masks/{split}_{region_id}.png"
                        mask_path = out_root / mask_rel
                        if args.overwrite_mask_pngs or not mask_path.exists():
                            Image.fromarray(raw_mask.astype(np.uint8) * 255).save(mask_path)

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
                            "sam_npz": f"sam_masks/{split}_{image_id}.npz",
                        })
                        feature_rows.append(vector)
                        labels_rows.append(weak_label)
                        split_indices[split].append(global_idx)
                        global_idx += 1
                        split_count += 1
                    except Exception as exc:
                        print(f"[warn] {split}/{image_id} mask {mask_i} skipped: {type(exc).__name__}: {exc}")
                        traceback.print_exc()

                if n % 50 == 0:
                    print(f"[{split}] {n}/{len(ids)} images; total_regions={global_idx}")
            except Exception as exc:
                print(f"[warn] image {split}/{image_id} skipped: {type(exc).__name__}: {exc}")
                traceback.print_exc()

        print(f"[{split}] done: {split_count} regions from {len(ids)} listed images")

    if not feature_rows:
        raise RuntimeError("No region features produced; check paths, SAM, and DINO setup.")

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
        "label_note": (
            "Region labels are weak labels assigned by VOC XML bbox IoU after SAM; "
            "-1 means unmatched. SAM proposals are generated without XML labels."
        ),
    }, indent=2))

    # Legacy VB-CGCD IncrementalLoader naming convention. Preserve only labelled regions,
    # matching the original loader's expectation that every training sample has a class ID.
    legacy_name = f"dino-vit{args.vit_arch}{args.patch_size}"
    legacy = out_root / legacy_name
    legacy.mkdir(exist_ok=True)
    for split, _ in (("trainval", "trainval_indices"), ("test", "test_indices")):
        idx = np.asarray(split_indices[split], dtype=np.int64)
        valid = idx[y[idx] >= 0]
        prefix = "" if split == "trainval" else "test_"
        np.save(legacy / f"{prefix}features-{legacy_name}.npy", X[valid])
        np.save(legacy / f"{prefix}labels-{legacy_name}.npy", y[valid])

    # Per-image label targets are retained separately for multilabel evaluation.
    print(f"Saved {len(X)} regions, feature_dim={X.shape[1]} to {out_root}")
    print(f"Weakly labelled: {(y >= 0).sum()}; unmatched (-1): {(y < 0).sum()}")
    print(f"SAM mask cache: {sam_dir}")


if __name__ == "__main__":
    main()
