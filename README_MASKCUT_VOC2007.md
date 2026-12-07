# MaskCut + DINO region vectors for VOC2007 / VB-CGCD

This adapter uses the official [CutLER MaskCut implementation](https://github.com/facebookresearch/CutLER) to propose class-agnostic regions, pools DINO patch tokens inside each region, and exports region-level feature vectors. `classifier/mngmm.py` and `clustering/gmm.py` are unchanged from the original VB-CGCD repository.

## 1. Requirements and paths

Clone CutLER separately and install its dependencies according to its official installation instructions. The MaskCut code requires its own dependencies (including Detectron2/CRF-related packages depending on the repository setup); the adapter imports the official `maskcut/maskcut.py` and its local modules.

Expected VOC root:

```text
VOC2007/
  Annotations/*.xml
  JPEGImages/*.jpg
  ImageSets/Main/trainval.txt
  ImageSets/Main/test.txt
```

## 2. Extract MaskCut regions and DINO features

Run from the VB-CGCD repository root:

```bash

CUDA_VISIBLE_DEVICES=2 python feature_extractor/maskcut_voc2007.py \
  --voc_trainval_root data/voctrainval_06-nov-2007/VOCdevkit/VOC2007 \
  --voc_test_root data/voctest_06-nov-2007/VOCdevkit/VOC2007 \
  --output_dir outputs/voc2007_maskcut_debug \
  --maskcut_root CutLER \
  --device cuda \
  --vit_arch base \
  --patch_size 8 \
  --max_images 5

CUDA_VISIBLE_DEVICES=0 python feature_extractor/maskcut_voc2007.py \
  --voc_trainval_root data/voc2012train/VOCdevkit/VOC2012 \
  --voc_test_root data/voc2012test/VOCdevkit/VOC2012 \
  --output_dir outputs/voc2012_maskcut_dino_vitb16 \
  --maskcut_root CutLER \
  --device cuda \
  --vit_arch base \
  --vit_feat k \
  --patch_size 16 \
  --fixed_size 480 \
  --num_masks 3 \
  --fixed_size 480 \
  --region_iou_threshold 0.3

CUDA_VISIBLE_DEVICES=2 python -u main.py \
  --dataset voc2007 \
  --data_dir outputs/voc2007_maskcut_dino_vitb16-6 \
  --pretrained_model_name dino-vitb16-sl \
  --load_mode t5 \
  --base 10 \
  --increment 2 \
  --num_classes 20 \
  --num_dim 384 \
  --num_labeled 400 \
  --num_novel_inc 10 \
  --num_known_inc 5 \
  --n_epochs 1000 \
  --lr 4e-6 \
  --batch-size 128 \
  --seed 0 \
  --multilabel_threshold 0.2 \
  --trail_name voc2007_maskcut_vbcgcd_inc2-6

CUDA_VISIBLE_DEVICES=1 python -u main.py \
  --dataset voc2007 \
  --data_dir outputs/voc2007_maskcut_dino_vitb16 \
  --pretrained_model_name dino-vitb16-sl \
  --load_mode t5 \
  --base 10 \
  --increment 2 \
  --num_classes 20 \
  --num_dim 384 \
  --num_labeled 600 \
  --num_novel_inc 100 \
  --num_known_inc 10 \
  --n_epochs 1000 \
  --lr 4e-6 \
  --batch-size 128 \
  --seed 0 \
  --multilabel_threshold 0.2 \
  --trail_name voc2007_maskcut_vbcgcd_inc2
```

For a quick smoke test, add `--max_images 10`. The first run may download DINO weights unless `--pretrain_path` is supplied.

## 3. Output files

```text
datasets/voc2007_regions/
  features.npy                 # all regions, float32 [N, D]
  labels.npy                   # weak single-label region labels; -1 = unmatched
  regions.jsonl                # region/image/split/mask/bbox/feature_index metadata
  image_labels.json            # VOC multi-label ground truth per image ID
  splits.json                  # trainval/test feature row indices and class mapping
  masks/*.png                  # binary pseudo-masks
  dino-vitbase8/
    features-dino-vitbase8.npy
    labels-dino-vitbase8.npy
    test_features-dino-vitbase8.npy
    test_labels-dino-vitbase8.npy
```

The root `features.npy` and `labels.npy` retain all proposals, including unmatched regions. The compatibility arrays under `dino-vitbase8/` contain only regions assigned a weak label because the original VB-CGCD session loader requires integer class IDs. `labels.npy` uses the canonical VOC order defined in the script: aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor.

Important: MaskCut itself generates the masks without reading VOC XML. After proposal generation, XML bounding boxes are used to assign a weak label to each region by maximum bbox IoU when IoU >= `--region_iou_threshold`. This is necessary to simulate the original VB-CGCD class-incremental loader. Unmatched proposals remain in the master feature files and metadata but are excluded from original VB-CGCD training/evaluation arrays. This adapter therefore does not claim fully label-free continual learning.

## 4. Run VB-CGCD

Example 10 base classes + 5 new classes per session (four sessions total including Session 0):

```bash
python -u main.py \
  --dataset voc2007 \
  --data_dir datasets/voc2007_regions \
  --pretrained_model_name dino-vitbase8 \
  --load_mode t5 \
  --base 10 \
  --increment 5 \
  --num_classes 20 \
  --num_dim 384 \
  --num_labeled 200 \
  --num_novel_inc 10 \
  --num_known_inc 5 \
  --n_epochs 1000 \
  --lr 4e-6 \
  --batch-size 128 \
  --seed 0 \
  --trail_name voc2007_maskcut_vbcgcd
```

`num_labeled` is the total number of labeled region vectors selected in Session 0; the original loader divides it by `base`. `num_novel_inc` is the number of vectors sampled per novel class per session, and `num_known_inc` controls replayed known vectors. Adjust these after checking per-class region counts; the original loader assumes enough examples exist for each requested quota.

## 5. Multilabel aggregation

After every session, `main.py` predicts the test region vectors using the current VB-CGCD classifier, groups region predictions by `image_id`, and writes:

```text
logs/<run>/voc_multilabel/session_XX_metrics.json
logs/<run>/voc_multilabel/session_XX_image_predictions.jsonl
```

The predicted image label set is the union of region top-1 labels. The per-image class score used for AP is the maximum region softmax score for that class. Metrics include micro/macro F1, micro precision/recall, Hamming loss, subset accuracy and macro AP, restricted to classes seen so far.

## Caveats

- The base VB-CGCD learner remains single-label per region; multilabel handling is added at image-level evaluation, not inside MNGMM/GMM.
- XML is used for weak region labels and image-level evaluation targets, not for generating MaskCut masks.
- MaskCut masks may be duplicates, incomplete, or background-like. Inspect masks and per-class proposal counts before running long experiments.
- This is an adapter implementation; test it on a small subset first. The full VOC2007 + CutLER dependency stack and GPU experiment have not been executed as part of this packaging step.
