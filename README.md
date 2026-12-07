<div align="center">

<h2>Continual Generalized Category Discovery:

Learning and Forgetting from a Bayesian Perspective</h2>

[Hao Dai](https://github.com/daihao42), [Jagmohan Chauhan](https://sites.google.com/view/jagmohan-chauhan/home)

University College London

University of Southampton

[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>
<div align="center">
<img src="figures/framework.png" alt="Visualization">
</div>

## Usage

### Installation

```
conda create -n vbcgcd python=3.12.2
conda activate vbcgcd
pip install -r requirements.txt
mkdir datasets
```

## Prepare Datasets

```
python feature_extractor/dino-cifar100.py --finetuned --output_dir datasets/cifar100
```

## Training

```
python main.py --base 50 --increment 10 --pretrained_model_name dino-vitb16-sl --data_dir datasets/cifar100 --trail_name mix_increment_mngmm_dinovb16_sl_cifar_100
```

## Citation

If you find our work useful, please cite our related paper:

```
# ICML 2025
@inproceedings{dai2025vbcgcd,
  title={Continual Generalized Category Discovery: Learning and Forgetting from a Bayesian Perspective},
  author={Dai, Hao and Chauhan, Jagmohan},
  booktitle={Proceedings of the 42nd International Conference on Machine Learning (ICML)},
  year={2025}
}

```
VOC2007 multilabel: {"stage": 5, "seen_classes": 20, "micro_f1": 0.5462323132609411, "macro_f1": 0.48979775850585466, "per_class_f1": [0.7661971830985915, 0.6811023622047244, 0.8741721854304636, 0.7317073170731707, 0.37777777777777777, 0.5583333333333333, 0.7827557058326289, 0.7142857142857143, 0.4697986577181208, 0.4522144522144522, 0.43356643356643354, 0.5947611710323575, 0.3137254901960784, 0.06806282722513089, 0.571945046999277, 0.034782608695652174, 0.47761194029850745, 0.4099616858237548, 0.4831932773109244, 0.0], "micro_precision": 0.594449418084154, "micro_recall": 0.5052503424136356, "hamming_loss": 0.06507786691835772, "subset_accuracy": 0.3006134969325153, "macro_ap": 0.519255736102533, "per_class_ap": {"0": 0.842626268840346, "1": 0.7202287064167796, "2": 0.9000746901719968, "3": 0.7845359885459686, "4": 0.30201142858498997, "5": 0.5396733272188434, "6": 0.8424040000603453, "7": 0.7649593903520787, "8": 0.41868755046222134, "9": 0.539188336041747, "10": 0.46172373767614705, "11": 0.7076811634642484, "12": 0.3209771122527854, "13": 0.16996754239228778, "14": 0.7403526430887276, "15": 0.03714635535422568, "16": 0.5777853437325885, "17": 0.34445382619090054, "18": 0.3391482973291081, "19": 0.03148901387432512}, "num_test_images": 4238, "num_test_regions": 5891, "mean_regions_per_image": 1.3900424728645588, "median_regions_per_image": 1.0, "images_with_at_most_1_region": 2722, "images_with_at_most_2_regions": 4105, "multilabel_threshold": 0.2, "prediction_rule": "Image-level max-pooling of region softmax scores; binary predictions use threshold on pooled scores."}
Metrics saved to: logs/voc2007_maskcut_vbcgcd_inc2-6_20261130-0420/voc_multilabel/session_05_metrics.json
Predictions saved to: logs/voc2007_maskcut_vbcgcd_inc2-6_20261130-0420/voc_multilabel/session_05_image_predictions.jsonl