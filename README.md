<div align="center">

<h2>Region-based Extension of VB-CGCD for Multi-label Continual Generalized Category Discovery</h2>

<b>Thanh Vo</b>, <b>Quang Khai Le</b>

Faculty of Computer Science and Engineering, Ho Chi Minh City University of Technology (HCMUT), VNU-HCM, Vietnam

[![Python](https://img.shields.io/badge/Python-3.10-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4.0-ee4c2c)](https://pytorch.org/)
[![JAX](https://img.shields.io/badge/JAX-0.4.34-9c27b0)](https://github.com/google/jax)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Checkpoints-blue)](https://huggingface.co/kari512/ML-VBCGCD)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

<img src="figures/pipeline.png" alt="Pipeline Overview" width="85%">

</div>

This repository contains the official implementation of **"Region-based Extension of VB-CGCD for Multi-label Continual Generalized Category Discovery"**. 

We extend [VB-CGCD](https://github.com/daihao42/VB-CGCD) (ICML 2025) to multi-label images by shifting the unit of classification from whole images to class-agnostic object regions proposed by [CutLER / MaskCut](https://github.com/facebookresearch/CutLER). Region features are extracted with a frozen DINO ViT-B/16 backbone, classified independently by a variational Bayesian Gaussian Mixture Model (`mngmm`), and max-pooled into image-level multi-label predictions.

* **GitHub Repository:** [lqk0512/ML-VBCGCD](https://github.com/lqk0512/ML-VBCGCD)
* **Pre-extracted Features & Model Checkpoints:** [Hugging Face Repository (kari512/ML-VBCGCD)](https://huggingface.co/kari512/ML-VBCGCD)

---

## 1. Repository Structure & Attribution

To ensure full transparency and reproducibility, components in this codebase are categorized as reused or newly implemented:

* **Reused from official VB-CGCD:**
  * `classifier/mngmm.py`: Multivariate Normal Gaussian Mixture Model classifier and SVI updates.
  * `clustering/gmm.py`: Online session clustering (adapted to use GMM clustering instead of k-means).
* **Included from official CutLER:**
  * `CutLER/maskcut/`: Bundled Normalized Cut affinity graph construction and DenseCRF mask refinement modules (no separate cloning required).
* **Our Implementation (New / Modified):**
  * `feature_extractor/maskcut_voc2007.py`: Extracts MaskCut proposals and **Key Pooling** (`vit_feat='k'`) region embeddings on PASCAL VOC 2007/2012, and assigns weak single-label training targets via bounding-box IoU ($\ge 0.3$).
  * `feature_extractor/extract_maskcut_crop_cls.py`: Extracts **Crop `[CLS]`** region embeddings by cropping images along cached MaskCut bounding boxes and encoding them with the final `[CLS]` token of frozen DINO ViT-B/16.
  * `feature_extractor/extract_voc_baselines.py`: Extracts features for the **`global_cls`** (whole-image `[CLS]`) and **`gt_box`** (ground-truth box Key Pooling) baselines.
  * `utils/dataloader.py` & `main.py`: Class-incremental data loader (`B10-Inc2`), image-level max-pooling aggregation ($	heta = 0.2$), and leak-free evaluation across all test regions.
  * `export_all_metrics.py`: Aggregates multi-seed logs into Markdown tables (`report_all_results.md`) reporting `Last AP`, `Avg AP`, `Micro/Macro-F1`, $M_d$, $M_f$, and proposal oracle recall.

---

## 2. Environment Setup

Experiments were conducted on a single **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB)** with:
* Python 3.10
* `torch==2.4.0`
* `jax==0.4.34`
* `scikit-learn==1.5.2`

### Installation

Install all required dependencies, including `pydensecrf` for MaskCut mask refinement:

```bash
pip install torch==2.4.0 torchvision jax==0.4.34 scikit-learn==1.5.2 numpy scipy pillow tqdm
pip install git+https://github.com/lucasb-eyer/pydensecrf.git
pip install huggingface_hub
```

---

## 3. Dataset & Checkpoints Preparation

### Dataset Setup

Download **PASCAL VOC 2007** (`trainval`: 5,011 images / `test`: 4,952 images) and **PASCAL VOC 2012** (`train`: 5,717 images / `val`: 5,823 images). Organize the directories as follows:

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

### Option A: Download Pre-extracted Features & Checkpoints (Fast Track)

Instead of re-running the feature extraction pipeline (which requires downloading heavy DINO weights and running MaskCut), you can download our pre-extracted `.npy` feature matrices and trained session checkpoints directly from Hugging Face:

```python
from huggingface_hub import snapshot_download

# Download all cached outputs and checkpoints directly into the repository root
snapshot_download(repo_id="kari512/ML-VBCGCD", local_dir="./", repo_type="model")
```

Or via Git LFS:

```bash
git lfs install
git clone https://huggingface.co/kari512/ML-VBCGCD temp_hf
cp -r temp_hf/outputs ./outputs
cp -r temp_hf/logs ./logs
rm -rf temp_hf
```

---

## 4. Reproducing the Paper's Results

### Option B: Extract Proposals and DINO ViT-B/16 Features from Scratch

Each feature representation is generated by its corresponding script in `feature_extractor/` and cached under `outputs/`. *(Add `--max_images 10` to any command for a quick smoke test).*

#### 1a. MaskCut Proposals + Key Pooling (`maskcut`)

* **PASCAL VOC 2007:**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python -u feature_extractor/maskcut_voc2007.py \
    --voc_trainval_root data/VOC2007 \
    --voc_test_root data/VOC2007 \
    --train_split trainval \
    --eval_split test \
    --output_dir outputs/voc2007_maskcut_dino_vitb16 \
    --maskcut_root CutLER \
    --device cuda \
    --vit_arch base \
    --vit_feat k \
    --patch_size 16 \
    --fixed_size 480 \
    --num_masks 3 \
    --region_iou_threshold 0.3
  ```

* **PASCAL VOC 2012:**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python -u feature_extractor/maskcut_voc2007.py \
  --voc_trainval_root data/VOC2012 \
  --voc_test_root data/VOC2012 \
  --train_split train \
  --eval_split val \
  --output_dir outputs/voc2012_maskcut_dino_vitb16 \
  --maskcut_root CutLER \
  --device cuda \
  --vit_arch base \
  --vit_feat k \
  --patch_size 16 \
  --fixed_size 480 \
  --num_masks 3 \
  --region_iou_threshold 0.3
  ```

#### 1b. MaskCut Crop `[CLS]` (`maskcut_crop_cls`, requires Step 1a)

* **PASCAL VOC 2007:**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python -u feature_extractor/extract_maskcut_crop_cls.py \
  --src_dir outputs/voc2007_maskcut_dino_vitb16 \
  --voc_trainval_root data/VOC2007 \
  --voc_test_root data/VOC2007 \
  --output_dir outputs/voc2007_maskcut_crop_cls_dino_vitb16 \
  --maskcut_root CutLER \
  --batch_size 64
  ```

* **PASCAL VOC 2012:**
  ```bash
  CUDA_VISIBLE_DEVICES=0 python -u feature_extractor/extract_maskcut_crop_cls.py \
  --src_dir outputs/voc2012_maskcut_dino_vitb16 \
  --voc_trainval_root data/VOC2012 \
  --voc_test_root data/VOC2012 \
  --output_dir outputs/voc2012_maskcut_crop_cls_dino_vitb16 \
  --maskcut_root CutLER \
  --batch_size 64
  ```

#### 1c. Baselines (`global_cls` and `gt_box`)

```bash
# PASCAL VOC 2007
for MODE in global_cls gt_box; do
  CUDA_VISIBLE_DEVICES=0 python -u feature_extractor/extract_voc_baselines.py \
    --mode ${MODE} \
    --voc_trainval_root data/VOC2007 \
    --voc_test_root data/VOC2007 \
    --train_split trainval \
    --eval_split test \
    --output_dir outputs/voc2007_${MODE}_dino_vitb16 \
    --maskcut_root CutLER
done

# PASCAL VOC 2012
for MODE in global_cls gt_box; do
  CUDA_VISIBLE_DEVICES=0 python -u feature_extractor/extract_voc_baselines.py \
    --mode ${MODE} \
    --voc_trainval_root data/VOC2012 \
    --voc_test_root data/VOC2012 \
    --train_split train \
    --eval_split val \
    --output_dir outputs/voc2012_${MODE}_dino_vitb16 \
    --maskcut_root CutLER
done
```

#### Generated Output Structure

```text
outputs/<dataset>_<method>_dino_vitb16/
├── features.npy                 # All train/test region features, float32 [N, 768]
├── labels.npy                   # Weak single-label IDs (0-19); -1 = unmatched
├── regions.jsonl                # Metadata (region_id, image_id, split, bbox, feature_index, label)
├── image_labels.json            # Image-level multi-label ground truth
├── splits.json                  # Train/test region indices
└── dino-vitb16-sl/              # Filtered labeled regions (label >= 0) for VB-CGCD session sampling
    ├── features-dino-vitb16-sl.npy
    ├── labels-dino-vitb16-sl.npy
    ├── test_features-dino-vitb16-sl.npy
    └── test_labels-dino-vitb16-sl.npy
```

### Step 2: Run Continual GCD Experiments (`B10-Inc2`)

We evaluate under a $10 + 2 \times 5$ class-incremental protocol (`base=10`, `increment=2`, 60 labeled regions/class in $S_0$, 100 unlabeled novel regions/class and 10 replayed regions/class in $S_1 \dots S_5$). A full 6-session run on cached features takes ~5–11 minutes.

To reproduce all 4 variants across seeds `0, 1, 2` on both VOC 2007 and VOC 2012:

```bash
for DS in voc2007 voc2012; do
  for METHOD in global_cls maskcut maskcut_crop_cls gt_box; do
    for SEED in 0 1 2; do
      CUDA_VISIBLE_DEVICES=0 python -u main.py \
        --dataset ${DS} \
        --data_dir outputs/${DS}_${METHOD}_dino_vitb16 \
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
        --seed ${SEED} \
        --multilabel_threshold 0.2 \
        --trail_name ${DS}_${METHOD}_vbcgcd_inc2_s${SEED}
    done
  done
done
```

### Step 3: Aggregate Multi-Seed Metrics

After training completes, generate the full summary report (`report_all_results.md`):

```bash
python export_all_metrics.py
```

---

## 5. Main Results

Evaluation results averaged over 3 random seeds ($	ext{mean} \pm 	ext{std}$) under the **B10-Inc2** protocol ($	heta = 0.2$, leak-free evaluation on all test regions):

| Method | Dataset | Last AP | Micro-F1 (%) | Macro-F1 (%) | Micro-P (%) | Micro-R (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Global-[CLS]** | VOC 2007 | 70.69 ± 0.82 | 63.28 ± 3.63 | 70.95 ± 1.28 | 79.91 ± 4.63 | 52.38 ± 2.99 |
| **Key Pooling** | VOC 2007 | 54.14 ± 1.01 | 55.17 ± 0.97 | 52.74 ± 1.07 | 53.60 ± 1.20 | 56.84 ± 0.74 |
| **R-VBCGCD (Crop [CLS])** | VOC 2007 | **66.49 ± 3.13** | **67.37 ± 1.31** | **68.81 ± 2.73** | **75.75 ± 1.50** | **60.66 ± 1.16** |
| **GT-box (key)** | VOC 2007 | 50.70 ± 1.16 | 46.87 ± 1.99 | 44.83 ± 0.46 | 50.39 ± 1.94 | 43.81 ± 2.01 |
| **Global-[CLS]** | VOC 2012 | 67.07 ± 3.52 | 60.81 ± 2.06 | 67.55 ± 3.30 | 76.10 ± 2.50 | 50.64 ± 1.74 |
| **Key Pooling** | VOC 2012 | 49.91 ± 1.53 | 52.61 ± 1.60 | 49.07 ± 1.74 | 51.18 ± 1.68 | 54.13 ± 1.50 |
| **R-VBCGCD (Crop [CLS])** | VOC 2012 | **65.93 ± 0.49** | **65.80 ± 0.71** | **68.38 ± 0.50** | **73.53 ± 0.91** | **59.55 ± 0.57** |
| **GT-box (key)** | VOC 2012 | 51.54 ± 0.55 | 52.09 ± 0.60 | 46.53 ± 0.27 | 56.87 ± 0.90 | 48.05 ± 0.40 |

---

## 6. Methodological Notes & Caveats

1. **Leak-Free Evaluation:** Unlike early prototypes that filtered test regions using ground-truth bounding boxes (`label >= 0`), the default evaluation pipeline (`--eval_all_regions`, enabled by default) classifies *every* proposed test region.
2. **Training Sampling:** MaskCut generates masks without XML annotations. However, to interface with VB-CGCD's class-incremental session loader during training, ground-truth bounding boxes are used to filter unmatched background regions ($	ext{IoU} < 0.3$) and balance class quotas (`num_labeled`, `num_novel_inc`). Class labels remain hidden from the learner during online sessions ($S_1 \dots S_5$).
3. **Single-Label Softmax per Region:** VB-CGCD outputs a softmax distribution over classes per region; multi-label predictions emerge from aggregating multiple distinct regions per image.

---

## Acknowledgements & Citation

This work was developed as a research project for CO3133 Deep Learning and Applications at **Ho Chi Minh City University of Technology (HCMUT)**. We sincerely thank **Tuan Khoi Nguyen** for valuable guidance and feedback throughout the project.

This codebase builds upon VB-CGCD and CutLER. If you use this code or the underlying methods, please cite:

```bibtex
@inproceedings{dai2025vbcgcd,
  title={Continual Generalized Category Discovery: Learning and Forgetting from a Bayesian Perspective},
  author={Dai, Hao and Chauhan, Jagmohan},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025}
}

@inproceedings{wang2023cut,
  title={Cut and learn for unsupervised object detection and instance segmentation},
  author={Wang, Xudong and Girdhar, Rohit and Yu, Stella X and Misra, Ishan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={3124--3134},
  year={2023}
}
```
