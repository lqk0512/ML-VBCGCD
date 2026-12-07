#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Time    : 2024/10/20
# @Author  : Hao Dai

import os
import sys
import time
import argparse
import json
from pathlib import Path

import numpy as np

import torch

import jax

from dataloaders.cifar100 import CIFAR100Loader
from dataloaders.tinyimagenet import TinyImageNetLoader
from dataloaders.imagenet100 import ImageNet100Loader
from dataloaders.cub200 import CUB200Loader
from dataloaders.voc2007 import VOC2007Loader

from classifier.mngmm import MNGMMClassifier

from clustering.gmm import GMMCluster

os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

# get the current time with a format yyyyMMdd-HHmm
def get_current_time():
    return time.strftime("%Y%m%d-%H%M", time.localtime())

def Clustering_alg(alg):
    if alg == 'gmm':
        return GMMCluster
    else:
        raise ValueError('Clustering algorithm not supported')

def Classifier_alg(alg):
    if alg == 'mngmm':
        return MNGMMClassifier
    else:
        raise ValueError('Classifier algorithm not supported')

def load_mode(args, loader):
    if args.load_mode == 't5':
        return loader.makeT5Loader()
    elif args.load_mode == 'vin':
        return loader.makeVinLoader()
    elif args.load_mode == 't10':
        return loader.makeT10Loader()
    else:
        raise ValueError('Load mode not supported')

def Dataloader(args):
    # make data loader
    if args.dataset == 'cifar100':
        cifar100loader = CIFAR100Loader(args = args)
        train_loader, test_loader, test_old_loader, test_all_loader = load_mode(args,cifar100loader)

    elif args.dataset == 'tinyimagenet':
        tinyimagenetloader = TinyImageNetLoader(args = args)
        train_loader, test_loader, test_old_loader, test_all_loader = load_mode(args, tinyimagenetloader)

    elif args.dataset == 'imagenet100':
        imageNet100Loader = ImageNet100Loader(args = args)
        train_loader, test_loader, test_old_loader, test_all_loader = load_mode(args, imageNet100Loader)

    elif args.dataset == 'cub200':
        cub200Loader = CUB200Loader(args = args)
        train_loader, test_loader, test_old_loader, test_all_loader = load_mode(args, cub200Loader)

    elif args.dataset == 'voc2007':
        voc_loader = VOC2007Loader(args=args)
        train_loader, test_loader, test_old_loader, test_all_loader = load_mode(args, voc_loader)

    else:
        raise ValueError('Dataset not supported')

    return train_loader, test_loader, test_old_loader, test_all_loader

def evaluate_voc_multilabel(args, classifier, stage, log_root):
    """Evaluate VOC2007 multi-label predictions at image level.

    Requirements:
      - features.npy: region features indexed by regions.jsonl["feature_index"]
      - regions.jsonl: one JSON object per region, including split,
        image_id, and feature_index. Regions with label=-1 are retained.
      - image_labels.json: flat mapping such as
        {"test/000001": [0, 7], "trainval/000005": [8]}

    Reports:
      - Full-test metrics over all test images.
      - Covered-image metrics over test images with at least one region.
      - Region coverage and per-class metrics.

    Note:
      Images without regions receive all-zero scores. This is intentional
      for full-test evaluation and is reported separately from covered-only
      evaluation.
    """
    import json
    from pathlib import Path
    from collections import defaultdict

    import numpy as np
    import jax.numpy as jnp

    from sklearn.metrics import (
        f1_score,
        precision_score,
        recall_score,
        average_precision_score,
        hamming_loss,
        accuracy_score,
    )

    # ---------------------------------------------------------
    # 1. Paths and configuration
    # ---------------------------------------------------------
    root = Path(args.data_dir)
    output_dir = Path(log_root) / "voc_multilabel"
    output_dir.mkdir(parents=True, exist_ok=True)

    num_classes = int(args.num_classes)
    base = int(args.base)
    increment = int(args.increment)

    # Stage 0 evaluates base classes; each subsequent stage adds classes.
    seen_count = min(num_classes, base + int(stage) * increment)
    threshold = float(getattr(args, "multilabel_threshold", 0.2))

    if not 0 < threshold < 1:
        raise ValueError(
            f"multilabel_threshold must be in (0, 1), got {threshold}"
        )

    features_path = root / "features.npy"
    regions_path = root / "regions.jsonl"
    image_labels_path = root / "image_labels.json"

    for path in (features_path, regions_path, image_labels_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation file not found: {path}")

    # ---------------------------------------------------------
    # 2. Load features and region metadata
    # ---------------------------------------------------------
    all_features = np.load(features_path, mmap_mode="r")

    if all_features.ndim != 2:
        raise ValueError(
            f"features.npy must be 2-D, got shape {all_features.shape}"
        )

    regions = []
    with regions_path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                region = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {regions_path}, line {line_number}"
                ) from exc

            # Only test regions are allowed in evaluation.
            if region.get("split") != "test":
                continue

            if "image_id" not in region:
                raise ValueError(
                    f"Missing image_id in regions.jsonl line {line_number}"
                )

            if "feature_index" not in region:
                raise ValueError(
                    f"Missing feature_index in regions.jsonl line {line_number}"
                )

            region["image_id"] = str(region["image_id"]).strip()
            regions.append(region)

    if not regions:
        raise ValueError(
            "No test regions found in regions.jsonl. "
            "Check the split field and generated metadata."
        )

    # Normalize IDs in case region metadata contains "test/000001".
    for region in regions:
        image_id = region["image_id"]
        if image_id.startswith("test/"):
            region["image_id"] = image_id.split("/", 1)[1]

    feature_indices = []
    for region in regions:
        try:
            idx = int(region["feature_index"])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid feature_index: {region['feature_index']!r}"
            ) from exc

        if idx < 0 or idx >= len(all_features):
            raise IndexError(
                f"feature_index={idx} is outside features.npy "
                f"with {len(all_features)} rows. "
                "Verify that feature_index indexes this exact feature file."
            )

        feature_indices.append(idx)

    feature_indices = np.asarray(feature_indices, dtype=np.int64)

    if len(np.unique(feature_indices)) != len(feature_indices):
        raise ValueError(
            "Duplicate feature_index values found among test regions. "
            "Verify the feature-to-region mapping before evaluation."
        )

    # IMPORTANT: keep all test regions, including regions with label=-1.
    X = np.asarray(all_features[feature_indices], dtype=np.float32)

    if not np.isfinite(X).all():
        raise ValueError("Test region features contain NaN or Inf.")

    print(f"[eval] feature file             : {features_path}")
    print(f"[eval] total feature rows       : {len(all_features)}")
    print(f"[eval] test regions             : {len(regions)}")
    print(f"[eval] selected feature shape   : {X.shape}")
    print(f"[eval] seen classes              : {seen_count}/{num_classes}")

    # ---------------------------------------------------------
    # 3. Load image-level GT; explicitly select test/ keys
    # ---------------------------------------------------------
    with image_labels_path.open("r", encoding="utf-8") as f:
        image_labels_all = json.load(f)

    if not isinstance(image_labels_all, dict):
        raise TypeError("image_labels.json must contain a JSON object.")

    # image_labels = {}

    # for key, labels in image_labels_all.items():
    #     if not isinstance(key, str):
    #         continue

    #     if not key.startswith("test/"):
    #         continue

    #     image_id = key.split("/", 1)[1]

    #     if image_id in image_labels:
    #         raise ValueError(f"Duplicate test image ID: {image_id}")

    #     if not isinstance(labels, list):
    #         raise TypeError(
    #             f"Expected a list of class IDs for {key}, "
    #             f"got {type(labels).__name__}"
    #         )

    #     parsed_labels = set()
    #     for label in labels:
    #         class_id = int(label)
    #         if not 0 <= class_id < num_classes:
    #             raise ValueError(
    #                 f"Class ID {class_id} for {key} is outside "
    #                 f"[0, {num_classes - 1}]. Check label indexing."
    #             )
    #         parsed_labels.add(class_id)

    #     image_labels[image_id] = sorted(parsed_labels)

    # if not image_labels:
    #     raise ValueError(
    #         "No image labels with prefix 'test/' were found. "
    #         "Refusing to evaluate on all JSON keys."
    #     )
    from pathlib import Path

    test_ids_path = Path(
        "data/voctest_06-nov-2007/VOCdevkit/VOC2007/"
        "ImageSets/Main/test.txt"
    )

    if not test_ids_path.exists():
        raise FileNotFoundError(
            f"Test split not found: {test_ids_path.resolve()}"
        )

    with test_ids_path.open("r") as f:
        test_ids = {
            line.strip()
            for line in f
            if line.strip()
        }

    print(f"[eval] test split IDs: {len(test_ids)}")

    if len(test_ids) != 4952:
        raise ValueError(
            f"Expected 4952 test IDs, found {len(test_ids)}"
        )

    image_labels = {}

    for key, labels in image_labels_all.items():
        if not isinstance(key, str):
            continue

        if "/" in key:
            split, image_id = key.split("/", 1)
            if split != "test":
                continue
        else:
            image_id = key
            if image_id not in test_ids:
                continue

        if image_id not in test_ids:
            continue

        if image_id in image_labels:
            raise ValueError(f"Duplicate test image ID: {image_id}")

        if not isinstance(labels, list):
            raise TypeError(
                f"Expected a list of class IDs for {key}, "
                f"got {type(labels).__name__}"
            )

        parsed_labels = set()
        for label in labels:
            class_id = int(label)
            if not 0 <= class_id < num_classes:
                raise ValueError(
                    f"Class ID {class_id} for {key} is outside "
                    f"[0, {num_classes - 1}]. Check label indexing."
                )
            parsed_labels.add(class_id)

        image_labels[image_id] = sorted(parsed_labels)

    missing_ids = test_ids - set(image_labels)
    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} test images are missing image-level GT. "
            f"Examples: {sorted(missing_ids)[:10]}"
        )

    print(f"[eval] test GT images: {len(image_labels)}")

    # VOC2007 test has 4,952 images in this dataset setup.
    expected_test_images = 4952
    if len(image_labels) != expected_test_images:
        raise ValueError(
            f"Expected {expected_test_images} test GT images, "
            f"found {len(image_labels)}. Check image_labels.json."
        )

    print(f"[eval] test GT images           : {len(image_labels)}")

    # ---------------------------------------------------------
    # 4. Match test regions to image-level GT
    # ---------------------------------------------------------
    regions_by_image = defaultdict(list)

    for region_idx, region in enumerate(regions):
        regions_by_image[region["image_id"]].append(region_idx)

    gt_ids = set(image_labels)
    region_ids = set(regions_by_image)

    images_with_regions = sorted(gt_ids & region_ids)
    images_without_regions = sorted(gt_ids - region_ids)
    region_images_without_gt = sorted(region_ids - gt_ids)

    if region_images_without_gt:
        examples = region_images_without_gt[:10]
        raise ValueError(
            f"{len(region_images_without_gt)} test region image IDs have "
            f"no matching test GT. Examples: {examples}. "
            "Check image_id normalization and split metadata."
        )

    coverage_ratio = len(images_with_regions) / len(gt_ids)

    print(f"[eval] images with regions      : {len(images_with_regions)}")
    print(f"[eval] images without regions   : {len(images_without_regions)}")
    print(f"[eval] coverage ratio           : {coverage_ratio:.4f}")

    # ---------------------------------------------------------
    # 5. Ground-truth matrix for all test images
    # ---------------------------------------------------------
    # Sort all test IDs so that every metric and prediction file is
    # reproducible. Images with no regions remain in this matrix.
    image_ids = sorted(image_labels)
    image_to_row = {image_id: i for i, image_id in enumerate(image_ids)}

    y_true = np.zeros((len(image_ids), num_classes), dtype=np.uint8)

    for image_id, labels in image_labels.items():
        row = image_to_row[image_id]
        for class_id in labels:
            y_true[row, class_id] = 1

    # ---------------------------------------------------------
    # 6. Run classifier on every test region
    # ---------------------------------------------------------
    # dummy_labels = np.zeros(len(X), dtype=np.int32)
    # X_processed = classifier.pre_processing(X, dummy_labels)

    # raw_scores = classifier._predict(
    #     jnp.asarray(X_processed),
    #     classifier.params,
    # )
    dummy_labels = np.zeros(len(X), dtype=np.int32)

    X_processed, _ = classifier.pre_processing(X, dummy_labels)

    r_, log_probs = classifier._predict(
        jnp.asarray(X_processed),
        classifier.params,
    )

    raw_scores = np.asarray(log_probs)

    if raw_scores.ndim != 2:
        raise ValueError(
            f"Classifier predictions must be 2-D, got {raw_scores.shape}"
        )

    if raw_scores.shape[0] != len(regions):
        raise ValueError(
            f"Classifier returned {raw_scores.shape[0]} predictions for "
            f"{len(regions)} regions."
        )

    if raw_scores.shape[1] < seen_count:
        raise ValueError(
            f"Classifier returned {raw_scores.shape[1]} output classes, "
            f"but {seen_count} seen classes are expected."
        )

    # Use only currently seen classes, then normalize scores.
    seen_scores = raw_scores[:, :seen_count].astype(np.float64)

    if not np.isfinite(seen_scores).all():
        raise ValueError("Classifier scores contain NaN or Inf.")

    # Stable softmax. If _predict already returns log probabilities,
    # this still produces normalized probabilities over seen classes.
    seen_scores -= seen_scores.max(axis=1, keepdims=True)
    region_probs_seen = np.exp(seen_scores)
    denominator = region_probs_seen.sum(axis=1, keepdims=True)
    region_probs_seen /= np.maximum(denominator, 1e-12)

    # Unseen classes receive score 0 at this stage.
    region_probs = np.zeros(
        (len(regions), num_classes), dtype=np.float32
    )
    region_probs[:, :seen_count] = region_probs_seen.astype(np.float32)

    # ---------------------------------------------------------
    # 7. Aggregate region probabilities to image-level scores
    # ---------------------------------------------------------
    # Max pooling: an image's score for a class is the highest region
    # probability for that class. Images without regions retain zero scores.
    y_score = np.zeros((len(image_ids), num_classes), dtype=np.float32)

    # for image_id, region_indices in regions_by_image.items():
    #     row = image_to_row[image_id]
    #     y_score[row] = np.max(region_probs[region_indices], axis=0)
    for image_id, region_indices in regions_by_image.items():
        row = image_to_row[image_id]
        labeled = [idx for idx in region_indices
                if int(regions[idx].get("label", -1)) >= 0]
        if labeled:
            y_score[row] = np.max(region_probs[labeled], axis=0)

    y_pred = (y_score >= threshold).astype(np.uint8)

    covered_rows = np.asarray(
        [image_to_row[image_id] for image_id in images_with_regions],
        dtype=np.int64,
    )

    # ---------------------------------------------------------
    # 8. Metric helper
    # ---------------------------------------------------------
    def calculate_metrics(y_true_subset, y_score_subset, y_pred_subset):
        # Evaluate only classes seen at the current stage.
        y_true_subset = y_true_subset[:, :seen_count]
        y_score_subset = y_score_subset[:, :seen_count]
        y_pred_subset = y_pred_subset[:, :seen_count]

        if len(y_true_subset) == 0:
            return {
                "num_images": 0,
                "micro_f1": None,
                "macro_f1": None,
                "micro_precision": None,
                "micro_recall": None,
                "hamming_loss": None,
                "subset_accuracy": None,
                "macro_ap": None,
                "per_class_f1": {},
                "per_class_ap": {},
            }

        class_f1 = f1_score(
            y_true_subset,
            y_pred_subset,
            average=None,
            labels=list(range(seen_count)),
            zero_division=0,
        )

        per_class_f1 = {
            str(c): float(class_f1[c])
            for c in range(seen_count)
        }

        per_class_ap = {}
        valid_aps = []

        for c in range(seen_count):
            positives = int(y_true_subset[:, c].sum())

            # AP is undefined if this subset has no positive GT for class c.
            if positives == 0:
                per_class_ap[str(c)] = None
                continue

            ap = float(
                average_precision_score(
                    y_true_subset[:, c],
                    y_score_subset[:, c],
                )
            )
            per_class_ap[str(c)] = ap
            valid_aps.append(ap)

        macro_ap = float(np.mean(valid_aps)) if valid_aps else None

        return {
            "num_images": int(len(y_true_subset)),
            "micro_f1": float(
                f1_score(
                    y_true_subset,
                    y_pred_subset,
                    average="micro",
                    zero_division=0,
                )
            ),
            "macro_f1": float(
                f1_score(
                    y_true_subset,
                    y_pred_subset,
                    average="macro",
                    labels=list(range(seen_count)),
                    zero_division=0,
                )
            ),
            "micro_precision": float(
                precision_score(
                    y_true_subset,
                    y_pred_subset,
                    average="micro",
                    zero_division=0,
                )
            ),
            "micro_recall": float(
                recall_score(
                    y_true_subset,
                    y_pred_subset,
                    average="micro",
                    zero_division=0,
                )
            ),
            "hamming_loss": float(
                hamming_loss(y_true_subset, y_pred_subset)
            ),
            "subset_accuracy": float(
                accuracy_score(y_true_subset, y_pred_subset)
            ),
            "macro_ap": macro_ap,
            "per_class_f1": per_class_f1,
            "per_class_ap": per_class_ap,
        }

    # ---------------------------------------------------------
    # 9. Full-test metrics and covered-only metrics
    # ---------------------------------------------------------
    full_metrics = calculate_metrics(y_true, y_score, y_pred)

    # covered_rows = np.asarray(
    #     [image_to_row[image_id] for image_id in images_with_regions],
    #     dtype=np.int64,
    # )

    covered_metrics = calculate_metrics(
        y_true[covered_rows],
        y_score[covered_rows],
        y_pred[covered_rows],
    )

    # Region-level diagnostics; labels are weak labels and are NOT used
    # to decide which test regions enter the image-level evaluation.
    num_labeled_regions = sum(
        int(region.get("label", -1)) >= 0 for region in regions
    )
    num_unlabeled_regions = len(regions) - num_labeled_regions

    metrics = {
        "dataset": "VOC2007",
        "stage": int(stage),
        "num_classes": int(num_classes),
        "num_seen_classes": int(seen_count),       
        "threshold": float(threshold),
        "num_test_images": int(len(image_ids)),
        "num_test_regions": int(len(regions)),
        "num_test_images_with_regions": int(len(images_with_regions)),
        "num_test_images_without_regions": int(len(images_without_regions)),
        "coverage_ratio": float(coverage_ratio),
        "num_labeled_test_regions": int(num_labeled_regions),
        "num_unlabeled_test_regions": int(num_unlabeled_regions),
        "feature_dim": int(X.shape[1]),
        "evaluation_protocol": (
            "Image-level multi-label evaluation; max-pool region "
            "probabilities; all test images included in full_test metrics; "
            "images without regions receive all-zero scores."
        ),
        "full_test": full_metrics,
        "covered_images_only": covered_metrics,
    }

    # ---------------------------------------------------------
    # 10. Save metrics and image predictions
    # ---------------------------------------------------------
    metrics_path = output_dir / f"session_{int(stage):02d}_metrics.json"
    predictions_path = (
        output_dir / f"session_{int(stage):02d}_image_predictions.jsonl"
    )

    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    with predictions_path.open("w", encoding="utf-8") as f:
        for row, image_id in enumerate(image_ids):
            record = {
                "image_id": image_id,
                "split": "test",
                "has_regions": image_id in regions_by_image,
                "num_regions": len(regions_by_image.get(image_id, [])),
                "ground_truth": [
                    int(c) for c in np.flatnonzero(y_true[row])
                ],
                "predicted": [
                    int(c) for c in np.flatnonzero(y_pred[row])
                ],
                "scores": [float(v) for v in y_score[row]],
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ---------------------------------------------------------
    # 11. Print a concise report
    # ---------------------------------------------------------
    print("\n========== VOC2007 MULTI-LABEL EVALUATION ==========")
    print(f"Stage                    : {stage}")
    print(f"Seen classes             : {seen_count}/{num_classes}")
    print(f"Test images              : {len(image_ids)}")
    print(f"Test regions             : {len(regions)}")
    print(f"Images with regions      : {len(images_with_regions)}")
    print(f"Images without regions   : {len(images_without_regions)}")
    print(f"Coverage                 : {coverage_ratio:.4f}")
    print(f"Threshold                : {threshold:.3f}")

    print("\n[Full test]")
    print(f"Micro-F1                 : {full_metrics['micro_f1']:.4f}")
    print(f"Macro-F1                 : {full_metrics['macro_f1']:.4f}")
    print(f"Micro-Precision          : {full_metrics['micro_precision']:.4f}")
    print(f"Micro-Recall             : {full_metrics['micro_recall']:.4f}")
    print(f"Macro-AP                 : {full_metrics['macro_ap']}")

    if covered_metrics["num_images"] > 0:
        print("\n[Images with regions only]")
        print(f"Images                   : {covered_metrics['num_images']}")
        print(f"Micro-F1                 : {covered_metrics['micro_f1']:.4f}")
        print(f"Macro-F1                 : {covered_metrics['macro_f1']:.4f}")
        print(f"Micro-Precision          : {covered_metrics['micro_precision']:.4f}")
        print(f"Micro-Recall             : {covered_metrics['micro_recall']:.4f}")
        print(f"Macro-AP                 : {covered_metrics['macro_ap']}")

    print(f"\nMetrics saved to         : {metrics_path}")
    print(f"Predictions saved to     : {predictions_path}")
    print("====================================================\n")

    return metrics


# def evaluate_voc_multilabel(args, classifier, stage, log_root):
#     """Evaluate region predictions as image-level multilabel predictions."""
#     from collections import Counter
#     from pathlib import Path
#     import json

#     import jax
#     import numpy as np
#     from sklearn.metrics import (
#         f1_score,
#         precision_score,
#         recall_score,
#         hamming_loss,
#         average_precision_score,
#     )

#     root = Path(args.data_dir)
#     model_dir = root / args.pretrained_model_name

#     test_x_path = (
#         model_dir / f"test_features-{args.pretrained_model_name}.npy"
#     )
#     test_y_path = (
#         model_dir / f"test_labels-{args.pretrained_model_name}.npy"
#     )
#     region_path = root / "regions.jsonl"
#     image_labels_path = root / "image_labels.json"

#     # ---------------------------------------------------------
#     # 1. Check required files
#     # ---------------------------------------------------------
#     for path in (
#         test_x_path,
#         test_y_path,
#         region_path,
#         image_labels_path,
#     ):
#         if not path.exists():
#             print(f"[VOC multilabel] skip: missing {path}")
#             return None

#     X = np.load(test_x_path).astype(np.float32)
#     y = np.load(test_y_path).astype(np.int64)

#     if X.ndim != 2:
#         raise ValueError(f"Expected 2D features, got shape={X.shape}")

#     # ---------------------------------------------------------
#     # 2. Load and align test regions
#     # ---------------------------------------------------------
#     regions = [
#         json.loads(line)
#         for line in region_path.read_text().splitlines()
#         if line.strip()
#     ]

#     regions = [
#         r for r in regions
#         if r.get("split") == "test"
#         and int(r.get("label", -1)) >= 0
#     ]

#     regions.sort(key=lambda r: int(r["feature_index"]))

#     if len(regions) != len(X) or len(y) != len(X):
#         raise ValueError(
#             f"Test data mismatch: features={len(X)}, "
#             f"labels={len(y)}, regions={len(regions)}"
#         )

#     # Assumes feature_index is contiguous from 0 for this feature array.
#     region_indices = np.asarray(
#         [int(r["feature_index"]) for r in regions],
#         dtype=np.int64,
#     )

#     if len(np.unique(region_indices)) != len(region_indices):
#         raise ValueError(
#             "Duplicate feature_index found in test regions. "
#             "Check regions.jsonl and feature extraction."
#         )

#     if not np.array_equal(
#         np.asarray([int(r["label"]) for r in regions]),
#         y,
#     ):
#         raise ValueError(
#             "test_labels does not match labels in regions.jsonl. "
#             "Check feature/label ordering."
#         )

#     # if not np.array_equal(region_indices, np.arange(len(X))):
#     #     raise ValueError(
#     #         "Test region feature_index is not aligned with feature arrays. "
#     #         "If feature_index is a global index across splits, replace "
#     #         "this check with the appropriate split-specific alignment check."
#     #     )

#     region_labels = np.asarray(
#         [int(r["label"]) for r in regions],
#         dtype=np.int64,
#     )

#     if not np.array_equal(region_labels, y):
#         raise ValueError(
#             "test_labels does not match labels in regions.jsonl. "
#             "Check feature/label ordering."
#         )

#     # ---------------------------------------------------------
#     # 3. Load image-level ground truth
#     # ---------------------------------------------------------
#     image_labels_all = json.loads(image_labels_path.read_text())

#     if not isinstance(image_labels_all, dict):
#         raise ValueError("image_labels.json must contain a JSON object.")

#     # Supported schemas:
#     # {"trainval": {...}, "test": {...}}
#     # or {"000001": [class_ids], ...}
#     if (
#         "test" in image_labels_all
#         and isinstance(image_labels_all["test"], dict)
#     ):
#         image_labels = image_labels_all["test"]
#     else:
#         image_labels = image_labels_all

#     image_ids = sorted({r["image_id"] for r in regions})

#     if not image_ids:
#         raise ValueError("No test images found in regions.jsonl.")

#     missing_gt = [
#         image_id for image_id in image_ids
#         if image_id not in image_labels
#     ]

#     if missing_gt:
#         raise ValueError(
#             f"{len(missing_gt)} test images are missing image-level GT. "
#             f"Examples: {missing_gt[:5]}"
#         )

#     # ---------------------------------------------------------
#     # 4. Determine classes seen at this stage
#     # ---------------------------------------------------------
#     n_classes = int(args.num_classes)
#     seen_count = min(
#         n_classes,
#         int(args.base) + int(stage) * int(args.increment),
#     )

#     if seen_count <= 0:
#         raise ValueError(f"Invalid seen_count={seen_count}")

#     y_true = np.zeros(
#         (len(image_ids), n_classes),
#         dtype=np.int32,
#     )
#     y_score = np.zeros(
#         (len(image_ids), n_classes),
#         dtype=np.float32,
#     )

#     row_by_image = {
#         image_id: i for i, image_id in enumerate(image_ids)
#     }

#     for i, image_id in enumerate(image_ids):
#         labels = image_labels[image_id]

#         if not isinstance(labels, (list, tuple, set)):
#             raise ValueError(
#                 f"Invalid labels for image {image_id}: {labels}"
#             )

#         for c in labels:
#             c = int(c)
#             if 0 <= c < seen_count:
#                 y_true[i, c] = 1

#     # ---------------------------------------------------------
#     # 5. Region-level inference
#     # ---------------------------------------------------------
#     Xp, _ = classifier.pre_processing(
#         X,
#         np.zeros(len(X), dtype=np.int64),
#     )

#     _, log_scores = classifier._predict(
#         jax.numpy.asarray(Xp),
#         classifier.params,
#     )

#     scores = np.asarray(log_scores)

#     if scores.ndim != 2 or scores.shape[0] != len(X):
#         raise ValueError(
#             f"Unexpected score shape={scores.shape}; "
#             f"expected ({len(X)}, num_classes)"
#         )

#     if scores.shape[1] < seen_count:
#         raise ValueError(
#             f"Classifier outputs {scores.shape[1]} classes, "
#             f"but {seen_count} classes are marked as seen."
#         )

#     if not np.isfinite(scores).all():
#         print("[VOC multilabel] Non-finite log_scores detected.")
#         print("Xp shape:", np.shape(Xp))
#         print("log_scores shape:", scores.shape)
#         print("NaN count:", np.isnan(scores).sum())
#         print("+Inf count:", np.isposinf(scores).sum())
#         print("-Inf count:", np.isneginf(scores).sum())

#         raise ValueError("Model log_scores contains NaN/Inf.")

#     # ---------------------------------------------------------
#     # 6. Mask unseen classes, then softmax
#     # ---------------------------------------------------------
#     scores = scores.copy()
#     scores[:, seen_count:] = -1e30

#     # Stable softmax
#     scores -= scores.max(axis=1, keepdims=True)
#     probs = np.exp(scores)
#     probs /= np.maximum(
#         probs.sum(axis=1, keepdims=True),
#         1e-12,
#     )

#     # ---------------------------------------------------------
#     # 7. Aggregate region scores into image-level scores
#     # ---------------------------------------------------------
#     # Max-pooling: each image receives the maximum region score
#     # for each class.
#     for region, prob in zip(regions, probs):
#         image_id = region["image_id"]
#         ridx = row_by_image[image_id]
#         y_score[ridx] = np.maximum(y_score[ridx], prob)

#     # Unseen classes are not evaluated at this stage.
#     y_score[:, seen_count:] = 0.0

#     # ---------------------------------------------------------
#     # 8. Generate multilabel predictions using a threshold
#     # ---------------------------------------------------------
#     tau = float(getattr(args, "multilabel_threshold", 0.2))

#     if not 0.0 <= tau <= 1.0:
#         raise ValueError(
#             f"multilabel_threshold must be in [0, 1], got {tau}"
#         )

#     y_pred = (
#         y_score[:, :seen_count] >= tau
#     ).astype(np.int32)

#     # ---------------------------------------------------------
#     # 9. Metrics
#     # ---------------------------------------------------------
#     y_true_seen = y_true[:, :seen_count]
#     y_pred_seen = y_pred[:, :seen_count]
#     y_score_seen = y_score[:, :seen_count]

#     aps = []
#     ap_per_class = {}

#     for c in range(seen_count):
#         # AP is undefined when a class has no positive GT examples.
#         if y_true_seen[:, c].sum() > 0:
#             ap = float(
#                 average_precision_score(
#                     y_true_seen[:, c],
#                     y_score_seen[:, c],
#                 )
#             )
#             aps.append(ap)
#             ap_per_class[str(c)] = ap
#         else:
#             ap_per_class[str(c)] = None

#     per_class_f1 = f1_score(
#         y_true_seen,
#         y_pred_seen,
#         average=None,
#         zero_division=0,
#     )

#     regions_per_image = Counter(
#         r["image_id"] for r in regions
#     )

#     region_counts = np.asarray(
#         [
#             regions_per_image.get(image_id, 0)
#             for image_id in image_ids
#         ],
#         dtype=np.int64,
#     )

#     metrics = {
#         "stage": int(stage),
#         "seen_classes": int(seen_count),

#         "micro_f1": float(
#             f1_score(
#                 y_true_seen,
#                 y_pred_seen,
#                 average="micro",
#                 zero_division=0,
#             )
#         ),

#         "macro_f1": float(
#             f1_score(
#                 y_true_seen,
#                 y_pred_seen,
#                 average="macro",
#                 zero_division=0,
#             )
#         ),

#         "per_class_f1": per_class_f1.tolist(),

#         "micro_precision": float(
#             precision_score(
#                 y_true_seen,
#                 y_pred_seen,
#                 average="micro",
#                 zero_division=0,
#             )
#         ),

#         "micro_recall": float(
#             recall_score(
#                 y_true_seen,
#                 y_pred_seen,
#                 average="micro",
#                 zero_division=0,
#             )
#         ),

#         "hamming_loss": float(
#             hamming_loss(y_true_seen, y_pred_seen)
#         ),

#         "subset_accuracy": float(
#             np.all(
#                 y_true_seen == y_pred_seen,
#                 axis=1,
#             ).mean()
#         ),

#         "macro_ap": (
#             float(np.mean(aps)) if aps else None
#         ),

#         "per_class_ap": ap_per_class,

#         "num_test_images": int(len(image_ids)),
#         "num_test_regions": int(len(regions)),

#         "mean_regions_per_image": float(
#             region_counts.mean()
#         ),
#         "median_regions_per_image": float(
#             np.median(region_counts)
#         ),
#         "images_with_at_most_1_region": int(
#             (region_counts <= 1).sum()
#         ),
#         "images_with_at_most_2_regions": int(
#             (region_counts <= 2).sum()
#         ),

#         "multilabel_threshold": tau,

#         "prediction_rule": (
#             "Image-level max-pooling of region softmax scores; "
#             "binary predictions use threshold on pooled scores."
#         ),
#     }

#     # ---------------------------------------------------------
#     # 10. Save results
#     # ---------------------------------------------------------
#     out_dir = Path(log_root) / "voc_multilabel"
#     out_dir.mkdir(parents=True, exist_ok=True)

#     metrics_path = (
#         out_dir / f"session_{stage:02d}_metrics.json"
#     )

#     metrics_path.write_text(
#         json.dumps(metrics, indent=2, ensure_ascii=False)
#     )

#     predictions_path = (
#         out_dir
#         / f"session_{stage:02d}_image_predictions.jsonl"
#     )

#     with predictions_path.open("w") as f:
#         for i, image_id in enumerate(image_ids):
#             record = {
#                 "image_id": image_id,
#                 "ground_truth": np.flatnonzero(
#                     y_true_seen[i]
#                 ).tolist(),
#                 "predicted": np.flatnonzero(
#                     y_pred_seen[i]
#                 ).tolist(),
#                 "scores": y_score_seen[i].tolist(),
#             }

#             f.write(
#                 json.dumps(record, ensure_ascii=False) + "\n"
#             )

#     print(
#         "VOC2007 multilabel:",
#         json.dumps(metrics, ensure_ascii=False),
#     )

#     print(f"Metrics saved to: {metrics_path}")
#     print(f"Predictions saved to: {predictions_path}")

#     return metrics

if __name__ == '__main__':
    # Parse the arguments
    parser = argparse.ArgumentParser(description='Generalized Class Incremental Learning')
    parser.add_argument('--dataset', type=str, default='cifar100', help='Dataset to learn (cifar100 / tinyimagenet / imagenet100 / cub200 / voc2007)')
    parser.add_argument('--data_dir', type=str, default='datasets/cifar100', help='Directory to the data')
    parser.add_argument('--load_mode', type=str, default='t5', help='Dataset Loader Mode (t5 / t10 / vin)')
    parser.add_argument('--pretrained_model_name', type=str, default='dino-vitb16', help='Name of the model')
    parser.add_argument('--base', type=int, default=50, help='Number of base classes')
    parser.add_argument('--increment', type=int, default=10, help='Number of incremental classes')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--trail_name', type=str, default=f'', help='Name of the trail')
    parser.add_argument('--clustering_alg', type=str, default='gmm', help='Clustering algorithm')
    parser.add_argument('--classifier_alg', type=str, default='mngmm', help='Classifier algorithm')
    parser.add_argument('--num_classes', type=int, default=100, help='Number of classes for the classifier')
    parser.add_argument('--num_labeled', type=int, default=200, help='VOC: total labeled regions sampled in Session 0')
    parser.add_argument('--num_novel_inc', type=int, default=10, help='VOC: number of regions sampled per new class per session')
    parser.add_argument('--num_known_inc', type=int, default=5, help='VOC: number of previously seen regions per class per session')
    parser.add_argument('--num_dim', type=int, default=384, help='Number of features\' dim for the classifier')
    parser.add_argument('--with_early_stop', default=True, action=argparse.BooleanOptionalAction, help='Whether to use early stop')
    parser.add_argument('--use_correct_scaling_factor', default=True, action=argparse.BooleanOptionalAction, help='Whether to use correct scaling factor')
    parser.add_argument("--n_epochs", type=int, default=1000, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=4e-6, help="Learning rate")
    parser.add_argument("--scaling-factor", type=float, default=1.2, help="Scaling factor for learning from arbitary")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size")
    parser.add_argument("--early_stop_ratio", type=float, default=0, help="R in early stop")
    parser.add_argument(
        "--multilabel_threshold",
        type=float,
        default=0.2,
        help="Threshold for image-level multilabel predictions",
    )
    args = parser.parse_args()

    # Set the random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng_key = jax.random.PRNGKey(args.seed)

    Clustering = Clustering_alg(args.clustering_alg)

    Classifier = Classifier_alg(args.classifier_alg)

    train_loader, test_loader, test_old_loader, test_all_loader = Dataloader(args)

    # if saved_models dir does not exist, create it
    log_saved_dir = f"{args.trail_name}_{get_current_time()}"
    if not os.path.exists(f"logs/{log_saved_dir}/saved_models"):
        os.makedirs(f"logs/{log_saved_dir}/saved_models")

    # same classifier for all stages, static expension
    s_classifier = Classifier(num_classes=args.num_classes, num_dim=args.num_dim, with_early_stop=args.with_early_stop)

    print(f"scaling factor: {args.scaling_factor}")
    s_classifier.init_parameters(n_epochs=args.n_epochs, lr=args.lr, log_dir=f"logs/{log_saved_dir}/log/stage0", save_dir=f"logs/{log_saved_dir}/saved_models/stage0", batch_size=args.batch_size, increment=args.increment, base=args.base, scaling_factor=args.scaling_factor, use_correct_scaling_factor=args.use_correct_scaling_factor, early_stop_ratio=args.early_stop_ratio)

    for i, (train_data, test_data, test_old_data, test_all_data) in enumerate(zip(train_loader, test_loader, test_old_loader, test_all_loader)): 
        if i == 0:
            testing_set = {'test_old': test_data, 'test_all': test_data, 'known_test': test_data}

            s_classifier.run(train_data._x, train_data._y, test_data._x, test_data._y, current_stage=i, testing_set=testing_set)
            if args.dataset == 'voc2007':
                evaluate_voc_multilabel(args, s_classifier, i, f"logs/{log_saved_dir}")

            known_test_data = test_data

        else:

            label_offset = args.base + (i-1)*args.increment

            clustering = Clustering(num_classes=args.increment, label_offset=args.base + (i-1)*args.increment)

            print(args.increment, (i-1)*args.increment)

            clustering.fit(train_data._x)

            pred = clustering.predict(train_data._x, train_data._y, with_known=True)

            print(np.unique(pred, return_counts=True))

            # for ngmm merge
            s_classifier._set_label_offset(label_offset)

            s_classifier.update_dir_infos(log_dir=f"logs/{log_saved_dir}/log/stage{i}", save_dir=f"logs/{log_saved_dir}/saved_models/stage{i}")

            testing_set = {'test_old': test_old_data, 'test_all': test_all_data, 'known_test': known_test_data}

            s_classifier.run(train_data._x, pred, test_data._x, test_data._y, current_stage=i, testing_set=testing_set)
            if args.dataset == 'voc2007':
                evaluate_voc_multilabel(args, s_classifier, i, f"logs/{log_saved_dir}")
