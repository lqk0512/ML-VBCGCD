#!/usr/bin/env python3
"""Download VOC2012 (if needed), generate MaskCut masks and DINO region features.

VOC XML annotations are used after proposal generation to assign weak region
labels by proposal-bbox / GT-bbox IoU and image-level multi-label targets.
Requires the official MaskCut implementation from facebookresearch/CutLER.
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


VOC_URL = "http://host.robots.ox.ac.uk/pascal/VOC/voc2012/VOCtrainval_11-May-2012.tar"
VOC_CLASSES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']


def download_file(url, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        print(f"[download] already exists: {destination}")
        return
    tmp = destination.with_suffix(destination.suffix + ".part")
    tmp.unlink(missing_ok=True)
    print(f"[download] {url}\n[download] -> {destination}")
    def report(block_count, block_size, total_size):
        downloaded = block_count * block_size
        if total_size > 0:
            print(f"\r  {downloaded / (1024**3):.2f}/{total_size / (1024**3):.2f} GiB ({min(100, downloaded * 100 / total_size):.1f}%)", end="")
        else:
            print(f"\r  {downloaded / (1024**3):.2f} GiB", end="")
    try:
        urllib.request.urlretrieve(url, tmp, reporthook=report)
        print()
        tmp.replace(destination)
    except Exception:
        print()
        tmp.unlink(missing_ok=True)
        raise


def ensure_voc2012(data_root, download=True, remove_archive=False):
    data_root = Path(data_root).resolve()
    voc_root = data_root / "VOCdevkit" / "VOC2012"
    image_dir = voc_root / "JPEGImages"
    ann_dir = voc_root / "Annotations"
    split_file = voc_root / "ImageSets" / "Main" / "trainval.txt"
    if not (image_dir.is_dir() and ann_dir.is_dir() and split_file.is_file()):
        if not download:
            raise FileNotFoundError(f"VOC2012 not found under {voc_root}; remove --no_download to download it")
        archive = data_root / "VOCtrainval_11-May-2012.tar"
        download_file(VOC_URL, archive)
        import tarfile
        print(f"[extract] {archive} -> {data_root}")
        with tarfile.open(archive, "r:*") as tf:
            tf.extractall(data_root)
        if remove_archive:
            archive.unlink(missing_ok=True)
    if not (image_dir.is_dir() and ann_dir.is_dir() and split_file.is_file()):
        raise FileNotFoundError(f"Expected JPEGImages/, Annotations/, and ImageSets/Main/trainval.txt under {voc_root}")
    return voc_root


def load_voc_annotations(voc_root, split):
    """Return records in the official VOC trainval or train/val split."""
    split_path = voc_root / "ImageSets" / "Main" / f"{split}.txt"
    if not split_path.exists():
        raise FileNotFoundError(f"Missing VOC split file: {split_path}")
    ids = [line.strip().split()[0] for line in split_path.read_text().splitlines() if line.strip()]
    records = []
    import xml.etree.ElementTree as ET
    for image_id in ids:
        xml_path = voc_root / "Annotations" / f"{image_id}.xml"
        if not xml_path.exists():
            continue
        root = ET.parse(xml_path).getroot()
        boxes, labels = [], []
        for obj in root.findall("object"):
            name_node = obj.find("name")
            if name_node is None or name_node.text not in VOC_CLASSES:
                continue
            bnd = obj.find("bndbox")
            if bnd is None:
                continue
            try:
                # VOC XML coordinates are 1-based inclusive; convert to 0-based half-open.
                x1 = float(bnd.findtext("xmin", "0")) - 1.0
                y1 = float(bnd.findtext("ymin", "0")) - 1.0
                x2 = float(bnd.findtext("xmax", "0"))
                y2 = float(bnd.findtext("ymax", "0"))
            except ValueError:
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            boxes.append([x1, y1, x2, y2])
            labels.append(VOC_CLASSES.index(name_node.text))
        records.append({"image_id": image_id, "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
                        "labels": np.asarray(labels, dtype=np.int64)})
    return records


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
    ap = argparse.ArgumentParser(description="Download VOC2012 and generate MaskCut + DINO region features with weak XML labels.")
    ap.add_argument("--data_root", default="data/voc2012", help="Dataset root; VOCdevkit/VOC2012 will be placed here")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--maskcut_root", required=True, help="Path to cloned facebookresearch/CutLER")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--vit_arch", choices=["base", "small"], default="base")
    ap.add_argument("--vit_feat", choices=["k", "q", "v", "kqv"], default="k")
    ap.add_argument("--patch_size", type=int, choices=[8, 16], default=16)
    ap.add_argument("--tau", type=float, default=0.15)
    ap.add_argument("--num_masks", type=int, default=3)
    ap.add_argument("--fixed_size", type=int, default=480)
    ap.add_argument("--pretrain_path", default=None)
    ap.add_argument("--region_iou_threshold", type=float, default=0.3)
    ap.add_argument("--max_images", type=int, default=0, help="Debug limit; 0 means all images")
    ap.add_argument("--split", choices=["trainval", "train", "val"], default="trainval")
    ap.add_argument("--no_download", action="store_true")
    ap.add_argument("--remove_archive", action="store_true", help="Delete the downloaded tar after extraction")
    args = ap.parse_args()

    voc_root = ensure_voc2012(args.data_root, download=not args.no_download, remove_archive=args.remove_archive)
    records = load_voc_annotations(voc_root, args.split)
    if args.max_images:
        records = records[:args.max_images]
    print(f"[VOC2012/{args.split}] images to process: {len(records)}")

    out_root = Path(args.output_dir).resolve()
    (out_root / "masks").mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    if str(device) != args.device:
        warnings.warn(f"Requested {args.device}, CUDA unavailable; using CPU")
    maskcut_module, backbone, densecrf, utils, metric, to_tensor, feat_dim = load_maskcut(args, device)

    image_records, feature_rows, labels_rows, image_labels = [], [], [], {}
    split_indices = []
    global_idx = 0
    image_dir = voc_root / "JPEGImages"

    for n, item in enumerate(records, 1):
        image_id, gt_boxes, gt_labels = item["image_id"], item["boxes"], item["labels"]
        image_path = image_dir / f"{image_id}.jpg"
        if not image_path.exists():
            image_path = image_dir / f"{image_id}.jpeg"
        if not image_path.exists():
            print(f"[skip] missing image: {image_path}")
            continue
        image_labels[image_id] = sorted(set(int(x) for x in gt_labels.tolist()))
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
                    pseudo = np.array(densecrf(image_np, bipartition), copy=True)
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
                        (orig_w, orig_h), Image.Resampling.NEAREST)
                    mask_np = np.array(mask_img, copy=True) > 0
                    bbox = mask_bbox(mask_np)
                    if bbox is None:
                        continue
                    patch_mask_img = Image.fromarray(mask_np.astype(np.uint8) * 255).resize(
                        (feat_w, feat_h), Image.Resampling.NEAREST)
                    patch_mask = np.array(patch_mask_img, copy=True) > 0
                    if not patch_mask.any():
                        continue
                    fm = torch.from_numpy(np.array(patch_mask, dtype=bool, copy=True)).to(patch_grid.device)
                    vector = patch_grid[:, fm].mean(dim=1).detach().float().cpu().numpy()
                    if not np.isfinite(vector).all():
                        continue
                    ious = np.asarray([box_iou(bbox, b) for b in gt_boxes], dtype=np.float32)
                    overlaps = np.where(ious >= args.region_iou_threshold)[0].tolist()
                    weak_label = int(gt_labels[int(ious.argmax())]) if len(ious) and float(ious.max()) >= args.region_iou_threshold else -1
                    region_id = f"{image_id}_r{mask_i}"
                    mask_rel = f"masks/{region_id}.png"
                    mask_img.save(out_root / mask_rel)
                    image_records.append({"region_id": region_id, "image_id": image_id, "split": args.split,
                        "mask_path": mask_rel, "bbox": [round(float(v), 3) for v in bbox],
                        "feature_index": global_idx, "label": weak_label,
                        "overlap_labels": sorted(set(int(gt_labels[j]) for j in overlaps)),
                        "mask_area_ratio": float(mask_np.mean())})
                    feature_rows.append(vector); labels_rows.append(weak_label); split_indices.append(global_idx); global_idx += 1
                except Exception as exc:
                    print(f"[warn] {image_id} mask {mask_i} skipped: {type(exc).__name__}: {exc}")
        except Exception as exc:
            import traceback
            print(f"[warn] image {image_id} skipped: {type(exc).__name__}: {exc}")
            traceback.print_exc()
        if n % 100 == 0:
            print(f"[{args.split}] {n}/{len(records)} images; regions={global_idx}")

    if not feature_rows:
        raise RuntimeError("No region features produced. Check CutLER dependencies, VOC paths and MaskCut settings.")
    X, y = np.asarray(feature_rows, dtype=np.float32), np.asarray(labels_rows, dtype=np.int64)
    np.save(out_root / "features.npy", X); np.save(out_root / "labels.npy", y)
    with (out_root / "regions.jsonl").open("w") as f:
        for row in image_records:
            f.write(json.dumps(row) + "\n")
    (out_root / "image_labels.json").write_text(json.dumps(image_labels, indent=2))
    (out_root / "splits.json").write_text(json.dumps({
        "class_names": VOC_CLASSES, "split": args.split, "indices": split_indices,
        "feature_dim": int(X.shape[1]), "num_regions": int(len(X)),
        "label_note": "Weak region labels assigned by VOC XML bounding-box IoU after MaskCut; -1 means unmatched.",
        "split_note": "All regions are generated from the selected official VOC split; split images before using separate train/test evaluation."
    }, indent=2))
    legacy_name = "dino-vitb16-sl" if args.vit_arch == "base" and args.patch_size == 16 else f"dino-vit{args.vit_arch}{args.patch_size}"
    legacy = out_root / legacy_name; legacy.mkdir(parents=True, exist_ok=True)
    valid = np.where(y >= 0)[0]
    np.save(legacy / f"features-{legacy_name}.npy", X[valid])
    np.save(legacy / f"labels-{legacy_name}.npy", y[valid])
    print(f"Saved {len(X)} region vectors, dim={X.shape[1]} to {out_root}")
    print(f"Weakly labeled regions: {(y >= 0).sum()}; unmatched regions (-1): {(y < 0).sum()}")
    print(f"Image-level label records: {len(image_labels)}")


if __name__ == "__main__":
    main()
