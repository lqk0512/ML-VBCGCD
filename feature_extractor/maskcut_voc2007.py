#!/usr/bin/env python3
"""Generate MaskCut regions and DINO region features for VOC2007.

MaskCut pseudo-masks are generated without VOC XML labels. XML is used only after
proposal generation to attach weak region labels for the original single-label
VB-CGCD training protocol and to create image-level evaluation targets.
"""
import argparse
import json
import os
import sys
import warnings
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms
from scipy import ndimage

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
            # VOC XML coordinates are 1-based; convert to 0-based half-open.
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


def load_maskcut(args, device):
    """Load the official CutLER MaskCut implementation from --maskcut_root."""
    root = Path(args.maskcut_root).resolve()
    maskcut_dir = root / "maskcut"
    if not (maskcut_dir / "maskcut.py").exists():
        raise FileNotFoundError(f"Cannot find {maskcut_dir / 'maskcut.py'}; pass --maskcut_root pointing to facebookresearch/CutLER")
    sys.path.insert(0, str(maskcut_dir))
    sys.path.insert(0, str(root / "third_party"))
    import dino
    import maskcut as maskcut_module
    from crf import densecrf
    from TokenCut.unsupervised_saliency_detection import utils, metric

    if args.vit_arch == "base":
        feat_dim = 768
        default_url = "https://dl.fbaipublicfiles.com/dino/dino_vitbase8_pretrain/dino_vitbase8_pretrain.pth" if args.patch_size == 8 else "https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth"
    else:
        feat_dim = 384
        default_url = "https://dl.fbaipublicfiles.com/dino/dino_deitsmall8_300ep_pretrain/dino_deitsmall8_300ep_pretrain.pth" if args.patch_size == 8 else "https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth"
    weights = args.pretrain_path or default_url
    backbone = dino.ViTFeat(weights, feat_dim, args.vit_arch, args.vit_feat, args.patch_size)
    backbone.eval().to(device)
    to_tensor = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    return maskcut_module, backbone, densecrf, utils, metric, to_tensor, feat_dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--voc_trainval_root",
        required=True,
        help="Path to VOC2007 inside VOCtrainval_06-Nov-2007",
    )
    ap.add_argument(
        "--voc_test_root",
        required=True,
        help="Path to VOC2007 inside VOCtest_06-Nov-2007",
    )
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--maskcut_root", required=True, help="Clone of https://github.com/facebookresearch/CutLER")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vit_arch", choices=["base", "small"], default="base")
    ap.add_argument("--vit_feat", choices=["k", "q", "v", "kqv"], default="k")
    ap.add_argument("--patch_size", type=int, choices=[8, 16], default=8)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--num_masks", type=int, default=3)
    ap.add_argument("--fixed_size", type=int, default=480)
    ap.add_argument("--pretrain_path", default=None)
    ap.add_argument("--region_iou_threshold", type=float, default=0.3)
    ap.add_argument("--max_images", type=int, default=0, help="Debug only; 0 means all images")
    ap.add_argument("--train_split", default="trainval")
    ap.add_argument("--eval_split", default="test")
    args = ap.parse_args()

    trainval_root = Path(args.voc_trainval_root).resolve()
    test_root = Path(args.voc_test_root).resolve()
    out_root = Path(args.output_dir).resolve()

    for root in (trainval_root, test_root):
        for subdir in ("JPEGImages", "Annotations", "ImageSets/Main"):
            if not (root / subdir).is_dir():
                raise FileNotFoundError(f"Missing directory: {root / subdir}")
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if str(device) != args.device:
        warnings.warn(f"Requested {args.device}, CUDA unavailable; using CPU")

    maskcut_module, backbone, densecrf, utils, metric, to_tensor, feat_dim = load_maskcut(args, device)
    image_records, feature_rows, labels_rows, image_labels = [], [], [], {}
    split_indices = {"trainval": [], "test": []}
    global_idx = 0

    for split in ("trainval", "test"):
        split_root = trainval_root if split == "trainval" else test_root

        split_file = split_root / "ImageSets" / "Main" / f"{dict(trainval=args.train_split, test=args.eval_split)[split]}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Missing split file: {split_file}")

        ids = [
            line.strip().split()[0]
            for line in split_file.read_text().splitlines()
            if line.strip()
        ]

        if args.max_images:
            ids = ids[:args.max_images]

        for n, image_id in enumerate(ids, 1):
            image_path = split_root / "JPEGImages" / f"{image_id}.jpg"
            xml_path = split_root / "Annotations" / f"{image_id}.xml"

            # Phần xử lý ảnh, MaskCut, feature và label
            # phía dưới giữ nguyên như code hiện tại.
            if not image_path.exists() or not xml_path.exists():
                print(f"[skip] missing image/XML for {image_id}")
                continue
            image = Image.open(image_path).convert("RGB")
            orig_w, orig_h = image.size
            gt_boxes, gt_labels = read_xml(xml_path)
            image_labels[image_id] = sorted(set(int(x) for x in gt_labels.tolist()))

            # Match the official MaskCut preprocessing/inference implementation.
            square = image.resize((args.fixed_size, args.fixed_size), Image.Resampling.LANCZOS)
            I_resize, w, h, feat_w, feat_h = utils.resize_pil(square, args.patch_size)
            tensor = to_tensor(I_resize).unsqueeze(0).to(device)
            with torch.no_grad():
                patch_features = backbone(tensor)[0]
                bipartitions, _, _ = maskcut_module.maskcut(
                    str(image_path), backbone, args.patch_size, args.tau,
                    N=args.num_masks, fixed_size=args.fixed_size, cpu=(device.type == "cpu")
                )
            # patch_features is [D, Hpatch*Wpatch] in the official MaskCut DINO wrapper.
            if patch_features.ndim == 3:
                patch_features = patch_features[0]
            patch_grid = patch_features.reshape(feat_dim, feat_h, feat_w)

            for mask_i, bipartition in enumerate(bipartitions):
                try:
                    # Make writable, contiguous arrays for NumPy/Cython libraries.
                    image_np = np.array(square, dtype=np.uint8, copy=True)
                    bipartition = np.array(
                        bipartition, dtype=np.float32, copy=True
                    )
                    bipartition = np.squeeze(bipartition)

                    if bipartition.ndim != 2:
                        raise ValueError(
                            f"Unexpected bipartition shape: {bipartition.shape}"
                        )

                    # DenseCRF refines the MaskCut proposal.
                    pseudo = densecrf(image_np, bipartition)
                    pseudo = np.array(pseudo, copy=True)
                    pseudo = ndimage.binary_fill_holes(pseudo >= 0.5)

                    # Compare original proposal and CRF-refined proposal.
                    m1 = torch.from_numpy(
                        np.array(bipartition >= 0.5, dtype=np.float32, copy=True)
                    )
                    m2 = torch.from_numpy(
                        np.array(pseudo, dtype=np.float32, copy=True)
                    )

                    if m1.shape != m2.shape:
                        raise ValueError(
                            f"Mask shape mismatch: {tuple(m1.shape)} vs "
                            f"{tuple(m2.shape)}"
                        )

                    if device.type == "cuda":
                        m1 = m1.to(device)
                        m2 = m2.to(device)

                    if float(metric.IoU(m1, m2)) < 0.5:
                        pseudo = np.zeros_like(pseudo, dtype=bool)

                    # Resize refined mask back to original image coordinates.
                    mask_img = Image.fromarray(
                        np.array(pseudo, dtype=np.uint8, copy=True) * 255
                    ).resize(
                        (orig_w, orig_h),
                        Image.Resampling.NEAREST,
                    )
                    mask_np = np.array(mask_img, copy=True) > 0

                    bbox = mask_bbox(mask_np)
                    if bbox is None:
                        continue

                    # Project the mask onto the DINO patch grid.
                    patch_mask_img = Image.fromarray(
                        mask_np.astype(np.uint8) * 255
                    ).resize(
                        (feat_w, feat_h),
                        Image.Resampling.NEAREST,
                    )
                    patch_mask = np.array(patch_mask_img, copy=True) > 0

                    if not patch_mask.any():
                        continue

                    fm = torch.from_numpy(
                        np.array(patch_mask, dtype=bool, copy=True)
                    ).to(patch_grid.device)

                    vector = (
                        patch_grid[:, fm]
                        .mean(dim=1)
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )

                    if not np.isfinite(vector).all():
                        continue

                    # Assign a weak label using XML bounding-box IoU.
                    ious = np.asarray(
                        [box_iou(bbox, b) for b in gt_boxes],
                        dtype=np.float32,
                    )
                    overlaps = np.where(
                        ious >= args.region_iou_threshold
                    )[0].tolist()

                    if len(ious) and float(ious.max()) >= args.region_iou_threshold:
                        best = int(ious.argmax())
                        weak_label = int(gt_labels[best])
                    else:
                        weak_label = -1

                    mask_rel = f"masks/{image_id}_r{mask_i}.png"
                    mask_img.save(out_root / mask_rel)

                    region_id = f"{image_id}_r{mask_i}"
                    record = {
                        "region_id": region_id,
                        "image_id": image_id,
                        "split": split,
                        "mask_path": mask_rel,
                        "bbox": [round(float(v), 3) for v in bbox],
                        "feature_index": global_idx,
                        "label": weak_label,
                        "overlap_labels": sorted(
                            set(int(gt_labels[j]) for j in overlaps)
                        ),
                        "mask_area_ratio": float(mask_np.mean()),
                    }

                    image_records.append(record)
                    feature_rows.append(vector)
                    labels_rows.append(weak_label)
                    split_indices[split].append(global_idx)
                    global_idx += 1

                except Exception as exc:
                    import traceback
                    print(
                        f"[warn] {image_id} mask {mask_i} skipped: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    traceback.print_exc()
            if n % 100 == 0:
                print(f"[{split}] {n}/{len(ids)} images; regions={global_idx}")

    if not feature_rows:
        raise RuntimeError("No region features produced. Check CutLER dependencies, VOC paths and MaskCut settings.")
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
        "label_note": "Region labels are weak labels assigned by XML bbox IoU after MaskCut; -1 means unmatched.",
    }, indent=2))

    
    # Compatibility mirror for the original VB-CGCD IncrementalLoader naming convention.
    # Use dino-vitb16-sl naming for the DINO ViT-B/16 backbone.
    # The loader filters unmatched (-1) proposals because original VB-CGCD
    # requires a class ID per sample.
    if args.vit_arch == "base" and args.patch_size == 16:
        legacy_name = "dino-vitb16-sl"
    else:
        legacy_name = f"dino-vit{args.vit_arch}{args.patch_size}"

    legacy = out_root / legacy_name
    legacy.mkdir(parents=True, exist_ok=True)

    for split, key in (
        ("trainval", "trainval_indices"),
        ("test", "test_indices"),
    ):
        idx = np.asarray(split_indices[split], dtype=np.int64)
        valid = idx[y[idx] >= 0]

        prefix = "" if split == "trainval" else "test_"

        np.save(
            legacy / f"{prefix}features-{legacy_name}.npy",
            X[valid],
        )
        np.save(
            legacy / f"{prefix}labels-{legacy_name}.npy",
            y[valid],
        )

    print(f"Saved {len(X)} region vectors, dim={X.shape[1]} to {out_root}")
    print(f"Weakly labeled regions: {(y >= 0).sum()}; unmatched regions (-1): {(y < 0).sum()}")

if __name__ == "__main__":
    main()
