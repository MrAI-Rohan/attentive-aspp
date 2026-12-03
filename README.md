# AttentiveASPP

**Attention-Based Multi-Scale Aggregation in DeepLabV3+ for High-Resolution Aerial Image Building Segmentation**

Rohan Lalwani, Yadvendra Pratap Singh, Surendra Kumar Sharma, Vinay Kumar
Manipal University Jaipur · Indian Institute of Remote Sensing (IIRS), ISRO

Presented at the *2026 IEEE India Geoscience and Remote Sensing Symposium (InGARSS 2026)*, Hyderabad.

This repository contains the code, experiment configurations and benchmark results for the paper. (The repository was previously named `ArielBS`; the old link redirects here.)

---

## Overview

Building footprint extraction from high-resolution aerial imagery supports urban planning and disaster response, but models trained on one region often degrade on another. DeepLabV3+ captures multi-scale context with Atrous Spatial Pyramid Pooling (ASPP), which combines its five branches with equal weight.

**AttentiveASPP** is a drop-in replacement for the ASPP module in DeepLabV3+. It changes two things:

1. **Channel attention per branch.** A Squeeze-and-Excitation block (256 → 16 → 256, sigmoid gate) recalibrates the output of each of the five ASPP branches.
2. **Depthwise scale aggregation.** The concatenation and 1×1 projection are replaced by a learned scalar weight for each branch, shared across channels and pixels, followed by a sigmoid, batch norm, ReLU and dropout (p = 0.5).

The module is encoder-agnostic and is applied to the output of segmentation_models_pytorch's `DeepLabV3Plus` without changing the encoder or decoder. The design is adapted from an attention-enhanced ASPP originally proposed for colonoscopy polyp segmentation (Gangrade et al., 2024).

The study asks a specific question: **does ASPP-level attention still help when the encoder already contains channel attention?** It compares vanilla and AttentiveASPP DeepLabV3+ across six ResNet-family encoders, evaluated zero-shot on an unseen city.

## Main results

Models are trained on a multi-source aerial building dataset and evaluated on the WHU Building Dataset test split (Christchurch, 0.3 m) **without fine-tuning**. Metric: IoU.

| Encoder | Native SE | DeepLabV3+ | + AttentiveASPP | ΔIoU |
|---|---|---|---|---|
| ResNet34 | No | 0.7163 | 0.7153 | −0.0010 |
| ResNet50 | No | 0.7213 | 0.7006 | −0.0207 |
| ResNet101 | No | 0.7101 | **0.7296** | +0.0195 |
| ResNet152 | No | 0.7069 | 0.7182 | +0.0113 |
| SE-ResNet50 | Yes | 0.7084 | 0.7159 | +0.0075 |
| SE-ResNet101 | Yes | 0.7279 | 0.7245 | −0.0034 |

AttentiveASPP improves three of the six configurations and lowers the other three, so the effect depends on the encoder. The largest gains appear on deeper plain-residual encoders. Vanilla DeepLabV3+ with SE-ResNet101 is already the second-best configuration overall.

Precision, recall, Dice and accuracy for each run are in [`benchmark_results.csv`](benchmark_results.csv).

### Limitations

- Each configuration was trained once (seed 42), so run-to-run variation has not been measured. Differences of a few thousandths of IoU, and possibly larger ones, may be within it.
- The explanations for the encoder-dependent behaviour are hypotheses and have not been tested by a component ablation.
- With 224 × 224 patches and output stride 16, the encoder's final feature map is 14 × 14, so the large-rate atrous branches (rates 24 and 36) cover mostly padding. Larger patches or rates matched to the feature-map size have not been studied.
- Evaluation is zero-shot on a single main benchmark (WHU). Results on the Massachusetts and Zanzibar test sets are in the CSV files, where the differences between the two models are small.

## Repository structure

```
├── models/
│   ├── mod_deeplab_v3_plus.py   # AttentiveASPP: ChannelAttention, DepthwiseScaleAggregation
│   └── model_factory.py         # builds unet / dlab / mod_dlab models from a config
├── data/                        # datasets, patch sampling, transforms, datamodule
├── configs/                     # one YAML file per experiment
├── trainer.py                   # training entry point (PyTorch Lightning + Weights & Biases)
├── training_module.py           # LightningModule: loss, metrics, optimisers
├── benchmark.py                 # sliding-window evaluation on full test images
├── loss_functions.py            # BCE + Dice loss
├── optimizer_factory.py
├── scheduler_factory.py
├── utils.py
├── benchmark_results.csv        # all test results (WHU, Massachusetts, Zanzibar, aggregate)
└── mz_benchmark.csv             # Massachusetts and Zanzibar only
```

In configurations, `name: dlab` is vanilla DeepLabV3+ and `name: mod_dlab` is DeepLabV3+ with AttentiveASPP.

## Installation

The code was developed with Python 3.13. Main dependencies:

```
torch
pytorch-lightning
segmentation-models-pytorch
albumentations
h5py
wandb
pyyaml
pandas
opencv-python
tqdm
```

Training logs to Weights & Biases, so run `wandb login` first.

## Data

Training and evaluation read images and masks from HDF5 files, each with an `images` and a `masks` dataset.

**Training:** `--train_h5` and `--val_h5` are *directories* containing:

```
re1_train.h5   re2_train.h5      # two training sources
re1_val.h5     re2_val.h5        # validation split (80:20) of each source
```

Images are resized to the patch size given in the configuration (224 by default).

**Evaluation:** `--h5_path` is a directory containing `whu_test.h5`, `massachusetts.h5` and `zanzibar.h5` (the datasets to run are chosen with `--datasets`). Masks should be stored as 0/1.

### Datasets

All data comes from public datasets. The HDF5 files themselves are **not included** in this repository: each one is simply one of the public datasets below converted to HDF5, with two keys, `images` and `masks`, and split into train, validation and test files.

**Training and validation** (two sources, each split 80:20 into `*_train.h5` and `*_val.h5`):

- A source of 8,716 patches of 224 × 224 pixels, assembled from fused satellite and aerial imagery taken mainly from the [Inria Aerial Image Labeling Dataset](https://project.inria.fr/aerialimagelabeling/), supplemented with UAV imagery from the [Satellite Image Building Segmentation dataset](https://github.com/GeospatialGeeks/Satellite-Image-Building-Segmentation).
- A source of 2,920 patches of 256 × 256 pixels from the [Ali data](https://www.kaggle.com/datasets/yangpeng1995/ali-data) dataset on Kaggle (resized to 224 × 224 during training).

**Evaluation** (zero-shot, test only):

- [WHU Building Dataset](https://gpcv.whu.edu.cn/data/building_dataset.html), aerial subset, test split (Christchurch, 0.3 m). This is the main benchmark.
- [Massachusetts Buildings Dataset](https://www.cs.toronto.edu/~vmnih/data/) (Mnih, 2013).
- [Zanzibar OpenAI Building Footprint Mapping](https://www.kaggle.com/datasets/sayantandas30011998/zanzibar-openai-building-footprint-mapping) by Sayantan Das on Kaggle: drone imagery over Zanzibar with building footprints, derived from the Open AI Tanzania challenge data.

### HDF5 format

Each `.h5` file contains two datasets:

| Key | Shape | Contents |
|---|---|---|
| `images` | `(N, H, W, 3)` | RGB images, `uint8` |
| `masks` | `(N, H, W)` | binary building masks (1 = building, 0 = background) |

All images within one file share the same size. The evaluation files need this because the sliding-window evaluator builds its patch index from the first image's shape. The two training files can have different patch sizes (224 and 256), since images are resized to the configured patch size.

## Training

```bash
python trainer.py \
  --config configs/mod_dl3_resnet101.yaml \
  --checkpoint_dir /path/to/checkpoints \
  --train_h5 /path/to/train_dir \
  --val_h5 /path/to/val_dir
```

To train the vanilla baseline with the same encoder, use `configs/dlab_resnet101.yaml`.

Default training setup (all configurations unless noted):

| Setting | Value |
|---|---|
| Input patch size | 224 × 224 |
| Optimizer | RAdam, learning rate 1e-4, weight decay 1e-4 |
| Scheduler | ReduceLROnPlateau on validation IoU (factor 0.5, patience 10, minimum 1e-6) |
| Loss | BCE + Dice |
| Epochs | up to 250, early stopping on validation IoU (patience 30) |
| Batch size | 64 (training), 128 (validation) |
| Precision | 16-bit mixed |
| Gradient clipping | 1.0 |
| Atrous rates / output stride | 12, 24, 36 / 16 |
| Encoder weights | ImageNet-pretrained |
| Seed | 42 |
| Augmentation | flips, 90° rotations, brightness/contrast, Gaussian noise |

The paper's experiments were run on a single NVIDIA T4 GPU. The `platform` field in the configuration sets the number of data-loading workers (`colab` uses 2); add `num_workers` to the configuration if you use another platform.

## Evaluation

```bash
python benchmark.py \
  --h5_path /path/to/eval_dir \
  --ckpt_path /path/to/checkpoints/mod_dl3_resnet101/mod_dl3_resnet101_best.ckpt \
  --patch_size 224 \
  --datasets 100
```

`--datasets` is a three-digit code that selects which test sets to run: the first digit is WHU test, the second Massachusetts and the third Zanzibar (`100` runs WHU only, `111` runs all three). Images are processed with a sliding window (stride of half the patch size), overlapping predictions are averaged, and the result is thresholded at 0.5. IoU, precision, recall, F1 and accuracy are computed from pixel counts pooled over the whole test set. Results are appended to `benchmark_results.csv`.

## Experiment configurations

| Configuration | What it is |
|---|---|
| `dlab_*.yaml` | Vanilla DeepLabV3+ with the named encoder |
| `mod_dl3_*.yaml` | DeepLabV3+ with AttentiveASPP |
| `mod_dl3_*_og.yaml` | AttentiveASPP with the default rates (12, 24, 36) and output stride 16. Needed where the plain `mod_dl3_*` file uses other settings (see below) |
| `mod_dl3_resnet101_atrate_1.yaml` | AttentiveASPP, rates 6, 12, 18, output stride 16 |
| `mod_dl3_resnet101_os_8_atrate_1.yaml` | AttentiveASPP, rates 6, 12, 18, output stride 8 |
| `mod_dl3_seresnet101.yaml`, `mod_dl3_convnext_tiny.yaml`, `mod_dl3_efficientnetb*.yaml` | AttentiveASPP with rates 6, 12, 18 and output stride 8 (batch size 32 for SE-ResNet101 and EfficientNet) |
| `dlab_convnext_tiny.yaml`, `*_efficientnetb3.yaml` | Additional ConvNeXt-Tiny and EfficientNet-B3 runs, not part of the six-encoder study in the paper |
| `whu/` | Training on WHU itself (in-distribution) |
| `unet_*.yaml`, `seresnet34_*.yaml`, `seresnet50_*.yaml` | U-Net and SE-ResNet baselines |

The results in the paper use the default rates and output stride (the plain `mod_dl3_*` files for ResNet34/50/101/152 and SE-ResNet50, and `mod_dl3_seresnet101_og.yaml` for SE-ResNet101), each compared with the matching `dlab_*` configuration.

## Citation

If you use this code, please cite the paper:

```bibtex
@inproceedings{lalwani2026attentiveaspp,
  title     = {AttentiveASPP: Attention-Based Multi-Scale Aggregation in DeepLabV3+ for High-Resolution Aerial Image Building Segmentation},
  author    = {Lalwani, Rohan and Singh, Yadvendra Pratap and Sharma, Surendra Kumar and Kumar, Vinay},
  booktitle = {2026 IEEE India Geoscience and Remote Sensing Symposium (InGARSS)},
  year      = {2026}
}
```

## Acknowledgements

Built on [segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models.pytorch) and PyTorch Lightning. The attention-enhanced ASPP idea is from Gangrade et al., "Modified DeepLabV3+ with multi-level context attention mechanism for colonoscopy polyp segmentation," *Computers in Biology and Medicine*, 2024.

## Contact

Rohan Lalwani · Manipal University Jaipur
