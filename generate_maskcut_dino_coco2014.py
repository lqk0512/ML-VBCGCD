#!/usr/bin/env python3
"""Download COCO2014 (if needed), generate MaskCut masks and DINO region features.

COCO2014 train2014 is used as the training split and val2014 as the evaluation
split. COCO instance annotations are used only after proposal generation:
- to assign weak region labels by proposal-bbox / GT-bbox IoU;
- to save image-level multi-label targets for evaluation.

The script uses the official MaskCut implementation from facebookresearch/CutLER.
"""
import argparse
import json
import os
import sys
import warnings
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from scipy import ndimage


COCO_URLS = {
    "train2014.zip": "http://images.cocodataset.org/zips/train2014.zip",
    "val2014.zip": "http://images.cocodataset.org/zips/val2014.zip",
    "annotations_trainval2014.zip": "http://images.cocodataset.org/annotations/annotations_trainval2014.zip",
}


def download_file(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[download] already exists: {destination}")
        return
    tmp = destination.with_suffix(destination.suffix + ".part")
    if tmp.exists():
        tmp.unlink()
    print(f"[download] {url}")
    print(f"[download] -> {destination}")

    def report(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            pct = min(100.0, downloaded * 100.0 / total_size)
            print(f"\r  {downloaded / (1024**3):.2f}/{total_size / (1024**3):.2f} GiB ({pct:.1f}%)", end="")
        else:
            print(f"\r  {downloaded / (1024**3):.2f} GiB", end="")

    try:
        urllib.request.urlretrieve(url, tmp, reporthook=report)
        print()
        tmp.replace(destination)
    except Exception:
        print()
        if tmp.exists():
            tmp.unlink()
        raise


def extract_zip(zip_path, destination, remove_archive=False):
    zip_path = Path(zip_path)
    destination = Path(destination)
    print(f"[extract] {zip_path} -> {destination}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(destination)
    if remove_archive:
        zip_path.unlink(missing_ok=True)


def ensure_coco2014(data_root, download=True, remove_archives=False):
    """Ensure train2014, val2014 and instances annotation JSONs exist."""
    data_root = Path(data_root).resolve()
    train_dir = data_root / "train2014"
    val_dir = data_root / "val2014"
    ann_dir = data_root / "annotations"
    train_ann = ann_dir / "instances_train2014.json"
    val_ann = ann_dir / "instances_val2014.json"

    required = [
        (train_dir, "COCO_train2014_*.jpg", "train2014.zip"),
        (val_dir, "COCO_val2014_*.jpg", "val2014.zip"),
    ]
    for directory, pattern, archive_name in required:
        has_images = directory.is_dir() and next(directory.glob(pattern), None) is not None
        if not has_images:
            if not download:
                raise FileNotFoundError(f"Missing images matching {directory / pattern}; enable downloading or prepare the dataset.")
            archive = data_root / archive_name
            download_file(COCO_URLS[archive_name], archive)
            extract_zip(archive, data_root, remove_archives)

    if not (train_ann.exists() and val_ann.exists()):
        if not download:
            raise FileNotFoundError(f"Missing COCO instance annotations under {ann_dir}")
        archive = data_root / "annotations_trainval2014.zip"
        download_file(COCO_URLS["annotations_trainval2014.zip"], archive)
        extract_zip(archive, data_root, remove_archives)

    for path in (train_ann, val_ann):
        if not path.exists():
            raise FileNotFoundError(f"Expected annotation file after extraction: {path}")
    return data_root, train_ann, val_ann


def load_coco_annotations(annotation_path):
    """Return image_id -> image metadata, image_id -> annotations."""
    data = json.loads(Path(annotation_path).read_text())
    categories = sorted(data["categories"], key=lambda x: int(x["id"]))
    cat_id_to_label = {int(cat["id"]): i for i, cat in enumerate(categories)}
    class_names = [cat["name"] for cat in categories]

    images = {int(im["id"]): im for im in data["images"]}
    anns_by_image = {image_id: [] for image_id in images}
    for ann in data["annotations"]:
        image_id = int(ann["image_id"])
        if image_id not in anns_by_image or int(ann.get("iscrowd", 0)) == 1:
            continue
        bbox = ann.get("bbox")
        cat_id = int(ann["category_id"])
        if bbox is None or cat_id not in cat_id_to_label or len(bbox) != 4:
            continue
        x, y, w, h = [float(v) for v in bbox]
        if w <= 0 or h <= 0:
            continue
        anns_by_image[image_id].append({
            "bbox": [x, y, x + w, y + h],
            "label": cat_id_to_label[cat_id],
        })
    return images, anns_by_image, class_names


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
    root = Path(args.maskcut_root).resolve()
    maskcut_dir = root / "maskcut"
    if not (maskcut_dir / "maskcut.py").exists():
        raise FileNotFoundError(
            f"Cannot find {maskcut_dir / 'maskcut.py'}; --maskcut_root should point to the CutLER repository"
        )
    sys.path.insert(0, str(maskcut_dir))
    sys.path.insert(0, str(root / "third_party"))
    import dino
    import maskcut as maskcut_module
    from crf import densecrf
    from TokenCut.unsupervised_saliency_detection import utils, metric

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
    return maskcut_module, backbone, densecrf, utils, metric, to_tensor, feat_dim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/coco2014", help="COCO root; train2014/, val2014/, annotations/")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--maskcut_root", required=True, help="Path to cloned facebookresearch/CutLER")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vit_arch", choices=["base", "small"], default="base")
    ap.add_argument("--vit_feat", choices=["k", "q", "v", "kqv"], default="k")
    ap.add_argument("--patch_size", type=int, choices=[8, 16], default=8)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--num_masks", type=int, default=3)
    ap.add_argument("--fixed_size", type=int, default=480)
    ap.add_argument("--pretrain_path", default=None)
    ap.add_argument("--region_iou_threshold", type=float, default=0.3)
    ap.add_argument("--max_images", type=int, default=0, help="Debug: maximum images per split; 0 means all")
    ap.add_argument("--splits", nargs="+", choices=["train2014", "val2014"], default=["train2014", "val2014"])
    ap.add_argument("--no_download", action="store_true", help="Do not download missing COCO files")
    ap.add_argument("--remove_archives", action="store_true", help="Delete downloaded ZIPs after extraction to save disk")
    args = ap.parse_args()

    data_root, train_ann_path, val_ann_path = ensure_coco2014(
        args.data_root, download=not args.no_download, remove_archives=args.remove_archives
    )
    split_info = {
        "train2014": (data_root / "train2014", train_ann_path, "train2014"),
        "val2014": (data_root / "val2014", val_ann_path, "val2014"),
    }

    out_root = Path(args.output_dir).resolve()
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if str(device) != args.device:
        warnings.warn(f"Requested {args.device}, CUDA unavailable; using CPU")

    maskcut_module, backbone, densecrf, utils, metric, to_tensor, feat_dim = load_maskcut(args, device)
    image_records, feature_rows, labels_rows, image_labels = [], [], [], {}
    split_indices = {"train2014": [], "val2014": []}
    global_idx = 0
    class_names = None

    for split in args.splits:
        image_dir, ann_path, split_name = split_info[split]
        images, anns_by_image, names = load_coco_annotations(ann_path)
        if class_names is None:
            class_names = names
        elif class_names != names:
            raise ValueError("COCO category ordering differs between train and validation annotations")

        image_ids = sorted(images.keys())
        if args.max_images:
            image_ids = image_ids[:args.max_images]
        print(f"[{split}] images to process: {len(image_ids)}")

        for n, image_id in enumerate(image_ids, 1):
            image_meta = images[image_id]
            file_name = image_meta["file_name"]
            image_path = image_dir / file_name
            if not image_path.exists():
                print(f"[skip] missing image: {image_path}")
                continue

            anns = anns_by_image.get(image_id, [])
            gt_boxes = np.asarray([a["bbox"] for a in anns], dtype=np.float32).reshape(-1, 4)
            gt_labels = np.asarray([a["label"] for a in anns], dtype=np.int64)
            image_labels[str(image_id)] = sorted(set(int(x) for x in gt_labels.tolist()))

            try:
                image = Image.open(image_path).convert("RGB")
                orig_w, orig_h = image.size
                square = image.resize((args.fixed_size, args.fixed_size), Image.Resampling.LANCZOS)
                I_resize, w, h, feat_w, feat_h = utils.resize_pil(square, args.patch_size)
                tensor = to_tensor(I_resize).unsqueeze(0).to(device)
                with torch.no_grad():
                    patch_features = backbone(tensor)[0]
                    bipartitions, _, _ = maskcut_module.maskcut(
                        str(image_path), backbone, args.patch_size, args.tau,
                        N=args.num_masks, fixed_size=args.fixed_size, cpu=(device.type == "cpu")
                    )
                if patch_features.ndim == 3:
                    patch_features = patch_features[0]
                patch_grid = patch_features.reshape(feat_dim, feat_h, feat_w)

                for mask_i, bipartition in enumerate(bipartitions):
                    try:
                        image_np = np.array(square, dtype=np.uint8, copy=True)
                        bipartition = np.array(bipartition, dtype=np.float32, copy=True).squeeze()
                        if bipartition.ndim != 2:
                            raise ValueError(f"Unexpected bipartition shape: {bipartition.shape}")

                        pseudo = densecrf(image_np, bipartition)
                        pseudo = np.array(pseudo, copy=True)
                        pseudo = ndimage.binary_fill_holes(pseudo >= 0.5)

                        m1 = torch.from_numpy(np.array(bipartition >= 0.5, dtype=np.float32, copy=True))
                        m2 = torch.from_numpy(np.array(pseudo, dtype=np.float32, copy=True))
                        if m1.shape != m2.shape:
                            raise ValueError(f"Mask shape mismatch: {tuple(m1.shape)} vs {tuple(m2.shape)}")
                        if device.type == "cuda":
                            m1, m2 = m1.to(device), m2.to(device)
                        if float(metric.IoU(m1, m2)) < 0.5:
                            pseudo = np.zeros_like(pseudo, dtype=bool)

                        mask_img = Image.fromarray(np.array(pseudo, dtype=np.uint8, copy=True) * 255).resize(
                            (orig_w, orig_h), Image.Resampling.NEAREST
                        )
                        mask_np = np.array(mask_img, copy=True) > 0
                        bbox = mask_bbox(mask_np)
                        if bbox is None:
                            continue

                        patch_mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255).resize(
                            (feat_w, feat_h), Image.Resampling.NEAREST
                        )
                        patch_mask = np.array(patch_mask_img, copy=True) > 0
                        if not patch_mask.any():
                            continue
                        fm = torch.from_numpy(np.array(patch_mask, dtype=bool, copy=True)).to(patch_grid.device)
                        vector = patch_grid[:, fm].mean(dim=1).detach().float().cpu().numpy()
                        if not np.isfinite(vector).all():
                            continue

                        ious = np.asarray([box_iou(bbox, b) for b in gt_boxes], dtype=np.float32)
                        overlaps = np.where(ious >= args.region_iou_threshold)[0].tolist()
                        if len(ious) and float(ious.max()) >= args.region_iou_threshold:
                            best = int(ious.argmax())
                            weak_label = int(gt_labels[best])
                        else:
                            weak_label = -1

                        region_id = f"{image_id}_r{mask_i}"
                        mask_rel = f"masks/{region_id}.png"
                        mask_img.save(out_root / mask_rel)
                        record = {
                            "region_id": region_id,
                            "image_id": str(image_id),
                            "split": split_name,
                            "mask_path": mask_rel,
                            "bbox": [round(float(v), 3) for v in bbox],
                            "feature_index": global_idx,
                            "label": weak_label,
                            "overlap_labels": sorted(set(int(gt_labels[j]) for j in overlaps)),
                            "mask_area_ratio": float(mask_np.mean()),
                        }
                        image_records.append(record)
                        feature_rows.append(vector)
                        labels_rows.append(weak_label)
                        split_indices[split].append(global_idx)
                        global_idx += 1
                    except Exception as exc:
                        import traceback
                        print(f"[warn] {image_id} mask {mask_i} skipped: {type(exc).__name__}: {exc}")
                        traceback.print_exc()

            except Exception as exc:
                import traceback
                print(f"[warn] image {image_id} skipped: {type(exc).__name__}: {exc}")
                traceback.print_exc()

            if n % 100 == 0:
                print(f"[{split}] {n}/{len(image_ids)} images; regions={global_idx}")

    if not feature_rows:
        raise RuntimeError("No region features produced. Check CutLER dependencies, COCO paths and MaskCut settings.")

    X = np.asarray(feature_rows, dtype=np.float32)
    y = np.asarray(labels_rows, dtype=np.int64)
    np.save(out_root / "features.npy", X)
    np.save(out_root / "labels.npy", y)
    with (out_root / "regions.jsonl").open("w") as f:
        for row in image_records:
            f.write(json.dumps(row) + "\n")
    (out_root / "image_labels.json").write_text(json.dumps(image_labels, indent=2))
    (out_root / "splits.json").write_text(json.dumps({
        "class_names": class_names or [],
        "category_label_note": "COCO category IDs are remapped to contiguous labels 0..79 using sorted category IDs.",
        "train2014_indices": split_indices["train2014"],
        "val2014_indices": split_indices["val2014"],
        "feature_dim": int(X.shape[1]),
        "num_regions": int(len(X)),
        "label_note": "Region labels are weak labels assigned by COCO instance bbox IoU after MaskCut; -1 means unmatched.",
        "split_note": "train2014 is the training split; val2014 is the evaluation split.",
    }, indent=2))

    if args.vit_arch == "base" and args.patch_size == 16:
        legacy_name = "dino-vitb16-sl"
    else:
        legacy_name = f"dino-vit{args.vit_arch}{args.patch_size}"
    legacy = out_root / legacy_name
    legacy.mkdir(parents=True, exist_ok=True)

    for split, prefix in (("train2014", ""), ("val2014", "test_")):
        idx = np.asarray(split_indices[split], dtype=np.int64)
        valid = idx[y[idx] >= 0]
        np.save(legacy / f"{prefix}features-{legacy_name}.npy", X[valid])
        np.save(legacy / f"{prefix}labels-{legacy_name}.npy", y[valid])

    print(f"Saved {len(X)} region vectors, dim={X.shape[1]} to {out_root}")
    print(f"Weakly labeled regions: {(y >= 0).sum()}; unmatched regions (-1): {(y < 0).sum()}")
    print(f"Image-level label records: {len(image_labels)}")
    print("Note: val2014 is used as evaluation/test for this pipeline; COCO2014 does not provide public test labels.")


if __name__ == "__main__":
    main()
