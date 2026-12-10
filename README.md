<div align="center">

<h2>Region-based Extension of VB-CGCD for Multi-label Continual Generalized Category Discovery</h2>

<b>Thanh Vo</b>, <b>Quang Khai Le</b>

Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (HCMUT), VNU-HCM, Vietnam

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-ee4c2c)](https://pytorch.org/)
[![JAX](https://img.shields.io/badge/JAX-0.4.34-9c27b0)](https://github.com/google/jax)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<img src="figures/pipeline.png" alt="Pipeline Overview" width="85%">

</div>

This repository extends [VB-CGCD](https://github.com/daihao42/VB-CGCD) (ICML 2025) to multi-label images by shifting the unit of classification from whole images to class-agnostic object regions proposed by [CutLER / MaskCut](https://github.com/facebookresearch/CutLER). Region features are extracted with a frozen DINO ViT-B/16 backbone, classified independently by VB-CGCD, and max-pooled into image-level multi-label predictions.

## 1. Repository Structure & Attribution

To ensure full transparency and reproducibility, components in this codebase are categorized as reused or newly implemented:

* **Reused from official VB-CGCD:**
  * `classifier/mngmm.py`: Multivariate Normal Gaussian Mixture Model classifier and SVI updates.
  * `clustering/gmm.py`: Online session clustering (adapted to use GMM clustering instead of k-means).
* **Included from official CutLER:**
  * `CutLER/maskcut/`: Bundled Normalized Cut affinity graph construction and DenseCRF mask refinement modules (no separate cloning required).
* **Our Implementation (New / Modified):**
  * `feature_extractor/maskcut_voc2007.py`: Extracts MaskCut proposals on PASCAL VOC 2007/2012, computes both **Key Pooling** and **Crop `[CLS]`** region embeddings, and assigns weak single-label training targets via bounding-box IoU ($\ge 0.3$).
  * `main.py` & `utils/multilabel_eval.py`: Class-incremental data loader (`B10-Inc2`), image-level max-pooling aggregation ($\theta = 0.2$), and leak-free evaluation across all test regions (reporting Micro/Macro-F1, AP, $M_d$, and $M_f$).

## 2. Environment Setup

Experiments were conducted on a single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** with:
* Python 3.10+
* `torch==2.4.0`
* `jax==0.4.34`
* `scikit-learn==1.5.2`

### Installation

Install all required dependencies, including `pydensecrf` for MaskCut mask refinement:

```bash
pip install torch==2.4.0 torchvision jax==0.4.34 scikit-learn==1.5.2 numpy scipy pillow tqdm
pip install git+https://github.com/lucasb-eyer/pydensecrf.git
```

## 3. Dataset Preparation

Download **PASCAL VOC 2007** (`trainval` 5,011 images / `test` 4,952 images) and **PASCAL VOC 2012** (`train` 5,717 images / `val` 5,823 images). Organize the directories as follows:

```text
data/
├── VOC2007/
│   ├── Annotations/*.xml
│   ├── JPEGImages/*.jpg
│   └── ImageSets/Main/{trainval.txt, test.txt}
└── VOC2012/
    ├── Annotations/*.xml
    ├── JPEGImages/*.jpg
    └── ImageSets/Main/{train.txt, val.txt}
```

## 4. Reproducing the Paper's Results

### Step 1: Extract Region Proposals and DINO Features

Extract MaskCut proposals ($N=3$ cuts, image size $480 \times 480$, DINO ViT-B/16) and cache region vectors.

* **For PASCAL VOC 2007:**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python feature_extractor/maskcut_voc2007.py \
    --voc_trainval_root data/VOC2007 \
    --voc_test_root data/VOC2007 \
    --output_dir outputs/voc2007_maskcut_dino_vitb16 \
    --maskcut_root CutLER \
    --device cuda \
    --vit_arch base \
    --patch_size 16 \
    --fixed_size 480 \
    --num_masks 3 \
    --region_iou_threshold 0.3
  ```

* **For PASCAL VOC 2012** (uses `val` as the test split since test annotations are private):
  ```bash
  CUDA_VISIBLE_DEVICES=0 python feature_extractor/maskcut_voc2007.py \
    --voc_trainval_root data/VOC2012 \
    --voc_test_root data/VOC2012 \
    --test_split val \
    --output_dir outputs/voc2012_maskcut_dino_vitb16 \
    --maskcut_root CutLER \
    --device cuda \
    --vit_arch base \
    --patch_size 16 \
    --fixed_size 480 \
    --num_masks 3 \
    --region_iou_threshold 0.3
  ```

*(Note: Add `--max_images 10` for a quick smoke test before running the full extraction).*

#### Generated Output Structure

```text
outputs/voc2007_maskcut_dino_vitb16/
├── features.npy                 # All test/train proposals, float32 [N, 768] (used for leak-free eval)
├── labels.npy                   # Weak single-label IDs (0-19); -1 = unmatched
├── regions.jsonl                # Metadata (image_id, split, mask, bbox, feature_index)
├── image_labels.json            # Image-level multi-label ground truth
├── splits.json                  # Image-level train/test split indices
└── dino-vitb16-sl/              # Filtered labeled regions for VB-CGCD session sampling
    ├── features-dino-vitb16-sl.npy
    └── labels-dino-vitb16-sl.npy
```

### Step 2: Run Continual GCD Experiments (`B10-Inc2`)

We evaluate under a $10 + 2 \times 5$ class-incremental protocol (`base=10`, `increment=2`, 60 labeled regions/class in $S_0$, 100 unlabeled novel regions/class and 10 replayed regions/class in $S_1 \dots S_5$). A full 6-session run on cached features takes ~5–11 minutes.

To reproduce **Table 1 & Table 2** across seeds `0, 1, 2`:

* **R-VBCGCD (Crop `[CLS]` Encoder) on VOC 2007:**
  ```bash
  for SEED in 0 1 2; do
    CUDA_VISIBLE_DEVICES=0 python -u main.py \
      --dataset voc2007 \
      --data_dir outputs/voc2007_maskcut_dino_vitb16 \
      --pretrained_model_name dino-vitb16-sl \
      --encoder_type crop_cls \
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
      --seed $SEED \
      --multilabel_threshold 0.2 \
      --trail_name voc2007_rvbcgcd_seed${SEED}
  done
  ```

* **Key Pooling Baseline on VOC 2007:**
  Change `--encoder_type key_pool` in the command above.

* **Global-`[CLS]` Baseline on VOC 2007:**
  Run `main.py` with `--encoder_type global_cls` (encodes full $224 \times 224$ images with single-label supervision from the largest bounding box).

* **VOC 2012 Runs:**
  Replace `--dataset voc2007` with `--dataset voc2012` and `--data_dir outputs/voc2012_maskcut_dino_vitb16`.

## 5. Multi-label Aggregation & Evaluation Logs

At the end of every session $S_t$ ($t = 0 \dots 5$), `main.py` evaluates **all test regions** (both matched and unmatched, ensuring zero test-time annotation leakage), groups posteriors $p(c \mid h_j)$ by `image_id`, and computes image-level scores via max-pooling:

$$
s_c(I) = \max_{j \in \mathcal{R}(I)} p(c \mid h_j), \qquad \hat{y}_c = \mathbb{I}[s_c(I) \ge 0.2]
$$

Results are saved automatically to:

```text
logs/<trail_name>/voc_multilabel/
├── session_00_metrics.json ... session_05_metrics.json
├── session_00_image_predictions.jsonl ... session_05_image_predictions.jsonl
└── continual_summary.json       # Last AP, Avg AP, Novelty Rate (Md), Forgetting Rate (Mf)
```

## 6. Methodological Notes & Caveats

1. **Leak-Free Evaluation:** Unlike early prototypes that filtered test regions using ground-truth boxes, the default evaluation pipeline (`--eval_all_regions`, enabled by default) classifies *every* proposed test region.
2. **Training Sampling:** MaskCut generates masks without XML annotations. However, to interface with VB-CGCD's class-incremental session loader during training, ground-truth bounding boxes are used to filter unmatched background regions ($\text{IoU} < 0.3$) and balance class quotas (`num_labeled`, `num_novel_inc`). Class labels remain hidden from the learner during online sessions ($S_1 \dots S_5$).
3. **Single-Label Softmax per Region:** VB-CGCD outputs a softmax distribution over classes per region; multi-label predictions emerge from aggregating multiple distinct regions per image.

## Acknowledgements & Citation
This work was developed as a research project for CO3133 Deep Learning and Applications at Ho Chi Minh City University of Technology (HCMUT). We sincerely thank Tuan Khoi Nguyen for valuable guidance and feedback throughout the project.

This codebase builds upon VB-CGCD and CutLER. If you use this code or the underlying methods, please cite:

```
# ICML 2025
@inproceedings{dai2025vbcgcd,
  title={Continual Generalized Category Discovery: Learning and Forgetting from a Bayesian Perspective},
  author={Dai, Hao and Chauhan, Jagmohan},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025}
}
```

```
@inproceedings{wang2023cut,
  title={Cut and learn for unsupervised object detection and instance segmentation},
  author={Wang, Xudong and Girdhar, Rohit and Yu, Stella X and Misra, Ishan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3124--3134},
  year={2023}
}
```