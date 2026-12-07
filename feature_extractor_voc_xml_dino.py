#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract DINO features from VOC2007 XML object crops and preserve labels.

One VOC XML object produces one feature vector and one ground-truth class ID.
XML bounding boxes are used for cropping; XML class labels are saved separately
for supervised Session 0 and evaluation. The extractor does not run CutLER.

Important:
- This script stores labels; it does NOT decide which sessions may use them.
- The CGCD training code must use labels only for supervised Session 0 and must
  hide ground-truth labels during later-session training/clustering.
- Object-level labels and image-level multi-label targets are saved separately.
"""
import argparse
import json
import warnings
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torchvision import transforms

VOC_CLASSES = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]
CLASS_TO_ID = {name: i for i, name in enumerate(VOC_CLASSES)}
NUM_CLASSES = len(VOC_CLASSES)


def read_xml(xml_path):
    """Read valid VOC boxes and class IDs; boxes are 0-based, half-open."""
    root = ET.parse(xml_path).getroot()
    boxes, labels, names = [], [], []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip().lower()
        box = obj.find("bndbox")
        if name not in CLASS_TO_ID or box is None:
            continue
        try:
            # VOC XML: 1-based inclusive -> 0-based half-open.
            x1 = float(box.findtext("xmin")) - 1.0
            y1 = float(box.findtext("ymin")) - 1.0
            x2 = float(box.findtext("xmax"))
            y2 = float(box.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(CLASS_TO_ID[name])
        names.append(name)
    return (
        np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
        np.asarray(labels, dtype=np.int64),
        names,
    )


def expand_box(box, width, height, margin):
    x1, y1, x2, y2 = map(float, box)
    dx, dy = (x2 - x1) * margin, (y2 - y1) * margin
    x1 = max(0, int(np.floor(x1 - dx)))
    y1 = max(0, int(np.floor(y1 - dy)))
    x2 = min(width, int(np.ceil(x2 + dx)))
    y2 = min(height, int(np.ceil(y2 + dy)))
    return [x1, y1, x2, y2]


def load_dino(device, arch):
    """Return normalized CLS features and the actual feature dimension."""
    hub_name = "dino_vitb16" if arch == "base" else "dino_vits16"
    model = torch.hub.load("facebookresearch/dino:main", hub_name, pretrained=True)
    model.eval().to(device)

    @torch.no_grad()
    def extract(batch):
        tokens = model.get_intermediate_layers(batch, n=1)[0]
        return F.normalize(tokens[:, 0].float(), p=2, dim=1)

    dim = 768 if arch == "base" else 384
    return extract, dim, hub_name


def make_image_multihot(image_ids, image_labels):
    """Create [num_images, 20] multi-hot targets in the supplied image order."""
    targets = np.zeros((len(image_ids), NUM_CLASSES), dtype=np.float32)
    for i, image_key in enumerate(image_ids):
        for label in image_labels.get(image_key, []):
            if 0 <= int(label) < NUM_CLASSES:
                targets[i, int(label)] = 1.0
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--voc_trainval_root", required=True)
    parser.add_argument("--voc_test_root", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--vit_arch", choices=["base", "small"], default="small")
    parser.add_argument(
        "--model_name", default="dino-vitb16-sl",
        help="Legacy directory/file name required by the existing VB-CGCD loader. "
             "This name does not select the backbone; --vit_arch does.",
    )
    parser.add_argument("--image_size", type=int, default=224)
    parser.add_argument("--crop_margin", type=float, default=0.10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--max_images", type=int, default=0,
                        help="Debug only; 0 means all images")
    args = parser.parse_args()

    trainval_root = Path(args.voc_trainval_root).resolve()
    test_root = Path(args.voc_test_root).resolve()
    out_root = Path(args.output_dir).resolve()

    for root in (trainval_root, test_root):
        for subdir in ("JPEGImages", "Annotations", "ImageSets/Main"):
            if not (root / subdir).is_dir():
                raise FileNotFoundError(f"Missing directory: {root / subdir}")

    requested_device = args.device
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        warnings.warn(f"Requested {requested_device}, CUDA unavailable; using CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(requested_device)

    extract_features, expected_dim, hub_name = load_dino(device, args.vit_arch)
    transform = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size), antialias=True),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225)),
    ])

    records = []
    feature_rows, label_rows = [], []
    split_indices = {"trainval": [], "test": []}
    image_labels = {"trainval": {}, "test": {}}
    split_image_ids = {"trainval": [], "test": []}
    global_idx = 0

    for split, split_root in (("trainval", trainval_root), ("test", test_root)):
        split_file = split_root / "ImageSets" / "Main" / f"{split}.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Missing split file: {split_file}")
        image_ids = [
            line.strip().split()[0]
            for line in split_file.read_text().splitlines() if line.strip()
        ]
        if args.max_images:
            image_ids = image_ids[:args.max_images]

        pending_crops, pending_metadata = [], []

        def flush_batch():
            nonlocal global_idx
            if not pending_crops:
                return
            batch = torch.stack(pending_crops).to(device)
            feats = extract_features(batch).cpu().numpy().astype(np.float32)
            if feats.ndim != 2 or feats.shape[1] != expected_dim:
                raise RuntimeError(
                    f"Unexpected feature shape {feats.shape}; expected (*, {expected_dim})"
                )
            for feat, meta in zip(feats, pending_metadata):
                meta["feature_index"] = global_idx
                records.append(meta)
                feature_rows.append(feat)
                label_rows.append(int(meta["label"]))
                split_indices[split].append(global_idx)
                global_idx += 1
            pending_crops.clear()
            pending_metadata.clear()

        for n, image_id in enumerate(image_ids, 1):
            image_path = split_root / "JPEGImages" / f"{image_id}.jpg"
            xml_path = split_root / "Annotations" / f"{image_id}.xml"
            if not image_path.exists() or not xml_path.exists():
                print(f"[skip] missing image/XML for {split}/{image_id}")
                continue

            try:
                with Image.open(image_path) as im:
                    image = im.convert("RGB")
                width, height = image.size
                boxes, labels, class_names = read_xml(xml_path)
                image_key = f"{split}/{image_id}"
                image_labels[split][image_id] = sorted(set(map(int, labels.tolist())))
                split_image_ids[split].append(image_id)

                for obj_idx, (box, label, class_name) in enumerate(
                    zip(boxes, labels, class_names)
                ):
                    crop_box = expand_box(box, width, height, args.crop_margin)
                    x1, y1, x2, y2 = crop_box
                    if x2 <= x1 or y2 <= y1:
                        continue
                    crop = image.crop((x1, y1, x2, y2))
                    pending_crops.append(transform(crop))
                    pending_metadata.append({
                        "region_id": f"{image_id}_obj{obj_idx}",
                        "image_id": image_id,
                        "image_key": image_key,
                        "split": split,
                        "object_index": obj_idx,
                        "bbox": [round(float(v), 3) for v in box.tolist()],
                        "crop_bbox": crop_box,
                        "label": int(label),
                        "class_name": class_name,
                    })
                    if len(pending_crops) >= args.batch_size:
                        flush_batch()

            except Exception as exc:
                print(f"[warn] {split}/{image_id} skipped: {type(exc).__name__}: {exc}")

            if n % 500 == 0:
                print(f"[{split}] {n}/{len(image_ids)} images; objects={global_idx}")

        flush_batch()
        print(f"[{split}] done; objects={len(split_indices[split])}, "
              f"images={len(split_image_ids[split])}")

    if not feature_rows:
        raise RuntimeError("No object features extracted. Check VOC paths and XML annotations.")

    X = np.asarray(feature_rows, dtype=np.float32)
    y = np.asarray(label_rows, dtype=np.int64)
    train_idx = np.asarray(split_indices["trainval"], dtype=np.int64)
    test_idx = np.asarray(split_indices["test"], dtype=np.int64)

    # Master arrays: each label aligns row-for-row with features.npy.
    out_root.mkdir(parents=True, exist_ok=True)
    np.save(out_root / "features.npy", X)
    np.save(out_root / "labels.npy", y)
    np.save(out_root / "eval_labels.npy", y)  # Explicit alias: ground-truth labels for evaluation.
    np.save(out_root / "trainval_features.npy", X[train_idx])
    np.save(out_root / "trainval_labels.npy", y[train_idx])
    np.save(out_root / "test_features.npy", X[test_idx])
    np.save(out_root / "test_labels.npy", y[test_idx])

    with (out_root / "regions.jsonl").open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    (out_root / "image_labels.json").write_text(
        json.dumps(image_labels, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    # Also save image-level targets as matrices with explicit image ordering.
    for split in ("trainval", "test"):
        ids = split_image_ids[split]
        targets = make_image_multihot(ids, image_labels[split])
        np.save(out_root / f"{split}_image_multihot_labels.npy", targets)
        (out_root / f"{split}_image_ids.json").write_text(
            json.dumps(ids, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    (out_root / "splits.json").write_text(json.dumps({
        "class_names": VOC_CLASSES,
        "trainval_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "feature_dim": int(X.shape[1]),
        "num_objects": int(len(X)),
        "num_trainval_objects": int(len(train_idx)),
        "num_test_objects": int(len(test_idx)),
        "num_trainval_images": len(split_image_ids["trainval"]),
        "num_test_images": len(split_image_ids["test"]),
        "label_note": (
            "Object labels are XML class IDs aligned row-wise with features. "
            "Use labels for supervised Session 0 and evaluation only; hide labels "
            "from later-session training/clustering. Image-level multi-hot targets "
            "are stored separately for image-level multi-label evaluation."
        ),
        "backbone": f"DINO ViT-{args.vit_arch.upper()}/16",
        "torch_hub_model": hub_name,
        "feature_dim_note": "Use --vit_arch small for 384-dim or base for 768-dim features.",
        "crop_margin": args.crop_margin,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    # Legacy files consumed by the original VB-CGCD loader. Keep true labels
    # here for Session 0; mask them in the training code for later sessions.
    legacy_name = args.model_name
    legacy = out_root / legacy_name
    legacy.mkdir(parents=True, exist_ok=True)
    np.save(legacy / f"features-{legacy_name}.npy", X[train_idx])
    np.save(legacy / f"labels-{legacy_name}.npy", y[train_idx])
    np.save(legacy / f"test_features-{legacy_name}.npy", X[test_idx])
    np.save(legacy / f"test_labels-{legacy_name}.npy", y[test_idx])
    np.save(legacy / f"eval_labels-{legacy_name}.npy", y[train_idx])
    np.save(legacy / f"test_eval_labels-{legacy_name}.npy", y[test_idx])
    np.save(legacy / f"trainval_image_multihot_labels.npy",
            make_image_multihot(split_image_ids["trainval"], image_labels["trainval"]))
    np.save(legacy / f"test_image_multihot_labels.npy",
            make_image_multihot(split_image_ids["test"], image_labels["test"]))

    print(f"Saved {len(X)} object features, dim={X.shape[1]} to {out_root}")
    print(f"Backbone: {hub_name}; actual feature dimension: {X.shape[1]}")
    print(f"Trainval objects: {len(train_idx)}; test objects: {len(test_idx)}")
    print(f"Trainval class counts: {dict(zip(*np.unique(y[train_idx], return_counts=True)))}")
    print(f"Test class counts: {dict(zip(*np.unique(y[test_idx], return_counts=True)))}")
    print("Ground-truth labels are preserved. Mask them in later-session CGCD training.")


if __name__ == "__main__":
    main()
