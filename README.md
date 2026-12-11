# Lesion-Aware Dual Attention and Adaptive Multiscale Fusion for Dermoscopic Skin Lesion Classification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23252739.svg)](https://doi.org/10.5281/zenodo.23252739)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-brightgreen)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official implementation of:

> **"Lesion-Aware Dual Attention and Adaptive Multiscale Fusion with Self-Supervised Convolutional Backbone for Dermoscopic Skin Lesion Classification"**
> Mohammad Aman Ullah Khan, Irfan Sadiq Rahat, Syed Khasim. Manuscript submitted, 2026. Citation details will be added on publication.

---

## Architecture

![Overall pipeline](assets/architecture.png)
*Figure 1. Full pipeline: DINOv3-pretrained ConvNeXt-B → LADA → ADSF → CSGA → 512-D embedding → adaptive-margin cosine classifier.*

<table>
<tr>
<td><img src="assets/lada.png" alt="LADA module" width="100%"><br><em>Figure 2. LADA: appearance channel attention (spatial mean + std → bottleneck MLP) and morphology spatial attention (DW 3×3 + DW 7×7) with residual fusion.</em></td>
<td><img src="assets/adsf.png" alt="ADSF module" width="100%"><br><em>Figure 3. ADSF: six parallel branches (local, dilated r=1/3/5/7, global) with input-dependent softmax weighting.</em></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="assets/csga.png" alt="CSGA module" width="60%"><br><em>Figure 4. CSGA: align the three feature levels to a common dimension, per-level sigmoid gates, gated weighted sum.</em></td>
</tr>
</table>

---

## Overview

A lesion-adaptive classification framework built on a DINOv3-pretrained ConvNeXt-B backbone, extended with three modules:

| Module | What it does |
|---|---|
| **LADA** (Lesion-Aware Dual Attention) | Separate appearance (channel) and morphology (spatial) attention branches; the appearance branch uses per-channel mean *and* standard deviation |
| **ADSF** (Adaptive Dilated Scale Fusion) | Six parallel branches per feature level (local, dilated r=1/3/5/7, global context) combined with input-dependent softmax weights |
| **CSGA** (Cross-Scale Gated Aggregation) | Aligns the three hierarchy levels to a common dimension and gates each level's contribution with learned sigmoid weights before summing |

A class-balanced adaptive margin objective (effective-number class weighting, inverse-fourth-root label-distribution-aware margins and a normalized cosine classifier) addresses the HAM10000 class imbalance (NV = 66.95% vs. DF = 1.15%).

---

## Results on HAM10000 (5-fold lesion-grouped cross-validation)

| Metric | Score |
|---|---|
| Accuracy | **99.36%** |
| Balanced Accuracy | **99.09%** |
| Macro F1 | **99.01%** |
| Macro AUROC | **0.99979** |
| Macro AUPRC | **0.99810** |
| MCC | **0.988** |
| ECE (after temperature scaling) | **0.46%** |

### vs. Baselines (same protocol)

| Model | Balanced Acc | Macro F1 |
|---|---|---|
| ResNet-50 | 94.82% | 94.37% |
| ConvNeXt V2 Base | 96.41% | 96.18% |
| Swin Transformer V2 Base | 96.87% | 96.63% |
| DINOv2 ViT-B/14 | 97.35% | 97.16% |
| DINOv3 ConvNeXt-B (backbone only) | 97.74% | 97.58% |
| PanDerm (dermatology foundation model) | 98.14% | 98.03% |
| **Ours (full model)** | **99.09%** | **99.01%** |

### External Validation

| Dataset | Balanced Acc | Macro F1 |
|---|---|---|
| ISIC 2017 | 97.24% | 97.08% |
| PAD-UFES-20 | 96.53% | 96.31% |
| BCN20000 | 95.81% | 95.47% |

### Confusion Matrix & Curves

<table>
<tr>
<td align="center"><img src="assets/confusion_matrix.jpg" width="100%"><br><em>Pooled 5-fold out-of-fold confusion matrix (counts + row %)</em></td>
<td align="center"><img src="assets/roc_curves.jpg" width="100%"><br><em>Per-class one-vs-rest ROC curves (macro AUROC = 0.99979)</em></td>
</tr>
<tr>
<td colspan="2" align="center"><img src="assets/pr_curves.jpg" width="60%"><br><em>Per-class one-vs-rest precision-recall curves (macro AUPRC = 0.99810)</em></td>
</tr>
</table>

### Dataset Samples

![HAM10000 samples](assets/dataset_samples.jpg)
*HAM10000 sample images: (A) raw dermoscopic images, (B) lesion masks, (C) masked lesion images.*

---

## Trained Weights and Fold Assignments

Checkpoints and data files are not stored in this GitHub repository. The five fold checkpoints (`fold{K}/best.pt`) and the lesion-grouped fold assignment file (`folds.csv`) are archived in the Zenodo record: https://doi.org/10.5281/zenodo.23252739

`folds.csv` can also be regenerated exactly with `python src/make_folds.py` (split seed 42).

---

## Data Layout

```
data/
  HAM10000/
    HAM10000_metadata.csv      # columns: image_id, lesion_id, dx, ...
    images/                    # ISIC_00xxxxx.jpg  (part_1 / part_2 subfolders OK)
  external/                    # populated by external_validation.py --build
    isic2017.csv
    padufes20.csv
    bcn20000.csv
```

Dataset sources:
- HAM10000: [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T)
- ISIC 2017: [ISIC Archive](https://www.isic-archive.com/)
- PAD-UFES-20: [Mendeley Data](https://doi.org/10.17632/zr7vgbcyr2.1)
- BCN20000: [ISIC Archive collection](https://api.isic-archive.com/collections/249/)

---

## Installation

```bash
git clone https://github.com/Mohammad-Aman-Ullah-Khan/dinov3-skin-lesion.git
cd dinov3-skin-lesion
pip install -r requirements.txt
```

**Backbone access:** `src/model.py` defaults to `facebook/dinov3-convnext-base-pretrain-lvd1689m` (gated). Accept the DINOv3 license on Hugging Face, then:

```bash
huggingface-cli login
```

For architecture debugging without the download, pass `--backbone-source timm` (ImageNet ConvNeXt-B; parameter counts and FLOP profiles match).

---

## Running the Pipeline

Run the scripts in this order:

```bash
# 1. Create the lesion-grouped 5-fold split + Table 3 leakage verification
python src/make_folds.py

# 2. Train with the reference hyperparameters (Table 6)
python src/train.py --all --skip-hso

# 2b. Nested Harmony Search Optimization as described in the paper (33 candidates per outer fold)
python src/train.py --all --hso

# 3. Inner-validation sanity check
python src/validate.py --fold 0 --calibrated

# 4. Pooled out-of-fold evaluation → Tables 7–12, Figures 5–7
python src/test.py

# 5. Ablation study → Table 14
python src/ablation.py --row backbone --all
python src/ablation.py --row lada    --all
python src/ablation.py --row adsf    --all
python src/ablation.py --row csga    --all
python src/ablation.py --row head    --all
python src/ablation.py --row full    --all

# 6. External validation → Table 15
python src/external_validation.py --build isic2017 \
    --src-csv <gt.csv> --image-dir <dir> --out-csv data/external/isic2017.csv
python src/external_validation.py --csv data/external/isic2017.csv --name ISIC2017

# 7. Complexity profiling → Table 17
python src/complexity.py --cpu
```

---

## File → Manuscript Mapping

| File | Manuscript section |
|---|---|
| `src/config.py` | Tables 5–6: architecture settings, fixed values, reference values, HSO search ranges |
| `src/make_folds.py` | §2.1–2.2, Tables 1–3: lesion-grouped split and leakage verification |
| `src/dataset.py` | §2.3, Table 4: preprocessing, training-only augmentation, inner validation split |
| `src/model.py` | §2.4–2.9: backbone, LADA, ADSF, CSGA, embedding, cosine head |
| `src/losses.py` | §2.9: class-balanced adaptive margin objective |
| `src/hso.py` | §2.10: Harmony Search (HMS = 8, HMCR = 0.90, PAR = 0.30, 25 improvisations) |
| `src/train.py` | §2.10, Table 6: per-fold training, mixed precision, early stopping, temperature scaling |
| `src/validate.py` | Inner-validation fold checkpoint evaluation |
| `src/test.py` | §3.1–3.4, Tables 7–12, Figures 5–7: held-out and pooled out-of-fold evaluation |
| `src/calibration.py` / `src/metrics.py` | §3.4 / all metric definitions |
| `src/ablation.py` | §3.6, Table 14 |
| `src/external_validation.py` | §3.7, Table 15: ISIC 2017, PAD-UFES-20, BCN20000 |
| `src/complexity.py` | §2.11, §3.8, Table 17 |

---

## Implementation Details

Settings used by the code (see `src/config.py`):

| Setting | Value |
|---|---|
| Backbone feature levels | Last three ConvNeXt-B stages (strides 8, 16, 32; 256, 512, 1024 channels) |
| LADA bottleneck reduction ratio | 8 |
| LADA morphology projection width | 64 channels |
| ADSF branch width | input channels ÷ 4 |
| ADSF weighting MLP hidden width | 256 |
| CSGA common aggregation dimension | 512 |
| Rotation | up to ±30° |
| Zoom | random resized crop, scale 0.80–1.00 |
| Color jitter | brightness 0.10, contrast 0.10, saturation 0.10, hue 0.02 |
| Hair removal | black-hat filtering + inpainting |
| Color normalization | Shades-of-Gray color constancy (p = 6) |
| ECE bins | 15 |
| HSO candidate training | full 60-epoch schedule (`--hso`); `--hso-epochs N` runs a shorter proxy budget |

---

## Key Design Choices

**Leakage-aware evaluation.** HAM10000 contains multiple images of the same lesion (26.18% of unique lesions appear in ≥ 2 images). All fold assignments are made at the lesion level, not the image level. The leakage verification (`make_folds.py`) confirms 0 overlapping lesion IDs across folds and 0 patient overlaps where patient identity can be verified.

**Calibration.** Before calibration the model has ECE = 20.93% despite 99.36% accuracy. The fitted temperature (T = 0.155, fit on validation data only, per fold) is below 1, so the uncalibrated probabilities were too spread out (underconfident) and temperature scaling sharpens them. ECE falls to 0.46% with no change in accuracy.

**Loss function.** The adaptive margin head combines effective-number class weighting (Cui et al., 2019) with inverse-fourth-root frequency-dependent margins (Cao et al., 2019) and a normalized cosine classifier. It differs from the original label-distribution-aware margin (LDAM) loss through the added class weighting and cosine normalization.

---

## License

This project is released under the [MIT License](LICENSE).

---

## Contact

**Mohammad Aman Ullah Khan**
mohammad.aman.ullah.khan.pi@gmail.com
