# PGMP: Physically-Grounded Manifold Projection Model for Generalizable Metal Artifact Reduction in Dental CBCT

[![Journal](https://img.shields.io/badge/Journal-Medical%20Image%20Analysis-004C97.svg)](https://www.sciencedirect.com/journal/medical-image-analysis)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C.svg)](https://pytorch.org/)
[![Release](https://img.shields.io/badge/Weights%20%26%20Samples-v1.0.0-2EA121.svg)](https://github.com/ricoleehduu/PGMP/releases/tag/v1.0.0)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official implementation, pretrained checkpoints, and de-identified evaluation samples for:

> **Physically-Grounded Manifold Projection Model for Generalizable Metal Artifact Reduction in Dental CBCT**  
> *Zhi Li\*, Yaqi Wang\*, Bingtao Ma, Yifan Zhang, Huiyu Zhou, Shuai Wang*  
> (\* Equal contribution)

---

## Overview

Metal artifacts in dental Cone-Beam Computed Tomography (CBCT) obscure tooth roots and alveolar bone, degrading diagnostic confidence and 3D anatomical segmentation. **PGMP** is a single-pass deterministic restoration framework tailored to dental CBCT:

1. **Anatomically-Adaptive Physics Simulation (AAPS)** (`aaps_simulation/`): Combines 120 kVp polychromatic X-ray attenuation, Poisson photon starvation (`N_0 = 5 × 10^3`), a calibrated convolutional scatter proxy (`SPR = 0.002`), and 3D CAD prosthetic placement on patient-specific dental twins to narrow the synthetic-to-real domain gap.
2. **DMP-Former** (`networks/jit_mar.py`): An isotropic Vision Transformer with a low-rank linear patch bottleneck (`BottleneckPatchEmbed`, `d_pca = 128 << D = 768`), Rotary Positional Embeddings (RoPE), and SwiGLU blocks that executes **strictly mask-free** single-pass restoration (`13.5 ms/slice` GPU forward pass on an RTX 4090; `~25 ms/slice` end-to-end).
3. **Semantic-Structural Alignment (SSA) & Training-Only ROI Edge Supervision** (`trainers/jit_trainer-REPA-MedDINOv3.py`): Adapts spatial representation alignment (iREPA) to frozen CT-pretrained **MedDINOv3** priors alongside training-only ROI Sobel edge supervision (`M_edge` is never required at inference), preserving cortical boundaries while curbing localized hallucinations.

<p align="center">
  <img src="assets/framework_overview.png" width="92%" alt="PGMP Framework Overview">
</p>

---

## Key Results (Revision R1)

### 1. Held-Out Patient-Split Paired Benchmark (`N = 1,153` slices)

| Method | Overall PSNR (dB) ↑ | Overall SSIM ↑ | Implant PSNR ↑ | Large-Metal PSNR ↑ |
| :--- | :---: | :---: | :---: | :---: |
| Input (MA) | 25.93 | 0.8129 | 25.98 | 24.63 |
| CNNMAR | 30.59 | 0.8676 | 30.53 | 29.48 |
| DuDoNet++ | 36.75 | 0.9050 | 37.28 | 37.93 |
| RISE-MAR | 36.37 | 0.9131 | 36.97 | 37.71 |
| DuDoDp | 32.61 | 0.8463 | 32.68 | 32.65 |
| CDM (Zhang et al., 2025) | 26.27 | 0.6628 | 26.67 | 24.89 |
| **PGMP (Ours)** | **36.80** | **0.9165** | **37.34** | **38.12** |

### 2. Four-Center Real Clinical CBCT Benchmark (`N = 986` severe-artifact slices, 4 scanners)

| Method | Streak Std (HU) ↓ | Bone Sharpness (Tenengrad) ↑ | ROI FID ↓ | RTX 4090 Time (ms/slice) ↓ |
| :--- | :---: | :---: | :---: | :---: |
| Input (Real MA) | 176.9 | 1125.4 | 214.48 | -- |
| CNNMAR | 156.2 | 1142.5 | 209.00 | 1.9 |
| DuDoNet++ (cal.) | 153.8 | 794.6 | 238.24 | 375.0 |
| RISE-MAR | 117.3 | 866.0 | 200.76 | 19.7 |
| CDM (Zhang et al., 2025) | 107.1 | 777.4 | 215.19 | 3800.0 |
| **PGMP (Ours)** | **108.5** (-38.7%) | **1034.4** (91.9% preserved) | 228.49 | **13.5** (>280× faster than CDM) |

- **Blinded Two-Clinician Visual Turing Test (`N = 100` ROI slices, 200 ratings)**: Pooled accuracy `52.0%` (`p = 0.6207` vs. 50% chance); physical realism `3.00 ± 1.14` (AAPS) vs. `2.96 ± 1.18` (Real Clinical), Mann–Whitney U `p = 0.8419`.
- **Downstream Unseen-Patient 3D Tooth Segmentation**: Global Dice improves from `0.890 ± 0.084` to **`0.929 ± 0.086`** (`p < 0.001`), with `+5.4%` gain in the maxilla (`0.872 -> 0.926`).

<p align="center">
  <img src="assets/clinical_comparison.png" width="92%" alt="Four-Center Clinical CBCT Comparison">
</p>

<p align="center">
  <img src="assets/pca_feature_maps.png" width="92%" alt="Multi-Layer PCA-RGB Feature Map Interpretability">
</p>

---

## Pretrained Weights & De-Identified Sample Data

All pretrained model checkpoints are hosted on [**GitHub Releases (`v1.0.0`)**](https://github.com/ricoleehduu/PGMP/releases/tag/v1.0.0):

- `pgmp_dmpformer_pretrained.pth`: Pretrained **PGMP (DMP-Former)** weights-only checkpoint (`state_dict`, mask-free `512×512` single-pass inference).
- `aaps_retrained_baselines.zip`: Unified AAPS-retrained baseline checkpoints (`CNNMAR`, `DuDoNet++`, `RISE-MAR`).
- `pgmp_deidentified_samples.zip`: Archive of the representative de-identified evaluation slices (also included directly in [`samples/`](samples/)).

### Included De-Identified Sample Subsets (`samples/`)
To enable immediate out-of-the-box reproducibility while strictly adhering to institutional medical ethics:
- **`samples/paired_aaps/`**: 12 representative held-out paired AAPS test slices (4 Small, 4 Medium, 4 Large metal-area tiers; `512×512` `float32` HU `.npy` arrays for `ma`, `gt`, and `mask`) + `manifest.csv` and `paired_preview.png`.
- **`samples/clinical_multicenter/`**: 8 representative severe-artifact real clinical slices (2 slices from each of the four scanner centers: `KaVo`, `MEYER`, `NewTom`, `i-CAT`), exported strictly as pure 2D `float32` HU `.npy` arrays with **all DICOM metadata, hospital identifiers, and patient IDs completely removed**.

> **Data Availability & Ethics Statement**: Full multi-center clinical CBCT volumes were retrospectively analyzed under institutional ethics approval and cannot be publicly redistributed in full; they are available from the corresponding author upon reasonable academic request subject to institutional data-sharing agreements.

---

## Quick Start

### 1. Installation
```bash
git clone https://github.com/ricoleehduu/PGMP.git
cd PGMP
pip install -r requirements.txt
```

### 2. Download Pretrained PGMP Checkpoint
Download `pgmp_dmpformer_pretrained.pth` from [Releases `v1.0.0`](https://github.com/ricoleehduu/PGMP/releases/tag/v1.0.0) and place it in `weights/pgmp_dmpformer_pretrained.pth`.

### 3. Run Mask-Free Inference on Included Samples
```bash
# Paired AAPS benchmark samples (computes Input vs. PGMP PSNR & comparison panels)
python inference.py --checkpoint weights/pgmp_dmpformer_pretrained.pth --input_dir samples/paired_aaps --output_dir outputs/paired_demo

# Four-center de-identified real clinical samples (computes peri-metal streak reduction)
python inference.py --checkpoint weights/pgmp_dmpformer_pretrained.pth --input_dir samples/clinical_multicenter --output_dir outputs/clinical_demo
```

---

## Repository Structure

```text
PGMP/
├── networks/              # DMP-Former (jit_mar.py), BottleneckPatchEmbed, RoPE/SwiGLU, & baselines
├── trainers/              # PGMP + MedDINOv3 SSA + ROI Edge Loss training loops
├── aaps_simulation/       # Polychromatic 120 kVp & 3D CAD metal artifact simulation pipeline
├── scripts/               # R1 evaluation metrics (distance-stratified FER, clinical physics, SVD rank)
├── samples/
│   ├── paired_aaps/       # 12 de-identified paired AAPS test slices (.npy + manifest + preview)
│   └── clinical_multicenter/  # 8 de-identified 4-center clinical slices (.npy + manifest + preview)
├── assets/                # Paper overview, clinical comparison, subtype stats & PCA feature figures
├── inference.py           # Standalone mask-free single-pass inference CLI
├── train.py               # Training entrypoint
└── requirements.txt
```

---

## Citation

```bibtex
@article{li2026pgmp,
  title={Physically-Grounded Manifold Projection Model for Generalizable Metal Artifact Reduction in Dental CBCT},
  author={Li, Zhi and Wang, Yaqi and Ma, Bingtao and Zhang, Yifan and Zhou, Huiyu and Wang, Shuai},
  journal={Medical Image Analysis},
  year={2026}
}
```

## Contact
For questions or academic data requests, please contact Shuai Wang (`shuaiwang.tai@gmail.com`).
