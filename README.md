# 9 UNets Fine-tuned on Epidural Brain CT Cases

A comparative study of **9 U-Net variants** fine-tuned for binary segmentation of epidural hematoma regions in brain CT scans. All models are trained for **100 epochs** on the same dataset and evaluated with a comprehensive set of segmentation and boundary metrics.

---

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Models](#models)
- [Evaluation Metrics](#evaluation-metrics)
- [Results](#results)
  - [Segmentation Metrics](#segmentation-metrics)
  - [Training / Validation Curves](#training--validation-curves)
  - [Prediction vs Ground Truth](#prediction-vs-ground-truth)
  - [Boundary Quality](#boundary-quality)
- [Project Structure](#project-structure)
- [How to Run](#how-to-run)

---

## Project Overview

Epidural hematoma is a critical neurological emergency detectable on brain CT scans as a hyperdense crescent-shaped region. This project benchmarks nine popular U-Net-based segmentation architectures on the same dataset to identify the best-performing model for this clinical task.

![UNet Architecture](Unet_Architecture.png)

---

## Dataset

| Split       | Images | Masks |
|-------------|--------|-------|
| Training    | 70%    | 70%   |
| Validation  | 10%    | 10%   |
| Test        | 20%    | 20%   |
| **Total**   | **1517** CT Images | **1517** Binary Masks |

![Training Dataset](Training%20Dataset.png)

---

## Models

The following nine architectures were fine-tuned:

| # | Model | Description |
|---|-------|-------------|
| 1 | **UNet (Dice Loss)** | Standard encoder-decoder with Dice loss |
| 2 | **Attention UNet** | UNet augmented with attention gates |
| 3 | **UNet+** (UNet Plus) | Nested dense skip connections |
| 4 | **UNet 3+** | Full-scale skip connections |
| 5 | **R2-UNet** | Recurrent residual UNet |
| 6 | **ResUNet** | Residual block encoder UNet |
| 7 | **U2Net** | Two-level nested UNet |
| 8 | **VNet** | Volumetric UNet with residual connections |
| 9 | **TransUNet** | Hybrid CNN + Vision Transformer encoder |

---

## Evaluation Metrics

### Segmentation Metrics
- **IoU** (Intersection over Union / Jaccard Index)
- **Precision**, **Recall** (Sensitivity)
- **Dice** (F1-Score)
- **Specificity**

![Segmentation Measures](Evaluation%20Segmentation%20Measures.png)

### Boundary Metrics
- **Hausdorff Distance (HD)** – maximum surface distance between predicted and ground truth boundaries
- **Mean Surface Distance (MSD)** – average surface distance

![Boundary Measures](Evaluation%20Boundary%20Measures.png)

---

## Results

### Segmentation Metrics

Results averaged over the test set (100-epoch models):

| Model | IoU ↑ | Precision ↑ | Recall ↑ | Dice ↑ | Specificity ↑ | HD ↓ | MSD ↓ |
|---|---|---|---|---|---|---|---|
| **UNet (Dice Loss)** | **0.7789** | 0.8793 | 0.8725 | **0.8685** | 0.9998 | 10.75 | 6.95 |
| **Attention UNet** | **0.7751** | 0.8749 | 0.8753 | **0.8673** | 0.9997 | 13.87 | 9.65 |
| **TransUNet** | 0.7683 | **0.8866** | 0.8548 | 0.8614 | 0.9997 | 11.65 | 11.65 |
| **U2Net** | 0.7642 | 0.8308 | **0.9067** | 0.8610 | 0.9997 | **6.90** | **4.47** |
| **ResUNet** | 0.7150 | **0.8726** | 0.8026 | 0.8204 | 0.9998 | 8.38 | 10.90 |
| **R2-UNet** | 0.7500 | 0.8316 | 0.8867 | 0.8499 | 0.9996 | 23.66 | 16.26 |
| **VNet** | 0.6020 | 0.6739 | 0.8504 | 0.7345 | 0.9986 | 65.93 | 41.04 |
| **UNet 3+** | 0.6020 | 0.6740 | 0.8504 | 0.7345 | 0.9986 | 65.93 | 41.04 |
| **UNet+** | 0.6651 | 0.8219 | 0.7812 | 0.7859 | 0.9996 | 11.99 | 5.98 |

> ↑ Higher is better &nbsp; ↓ Lower is better

![Comparison of 9 UNets](Comparison%20of%209%20Unet.png)

---

### Training / Validation Curves

**Dice Metric during Training**

![Training Validation Dice Charts](Training-Validation%20Dice%20Charts.png)

**Loss Function during Training**

![Training Validation Loss Charts](Training-Validation%20Loss%20Charts.png)

---

### Prediction vs Ground Truth

Left: Ground Truth mask &nbsp;|&nbsp; Right: Predicted mask

![Prediction vs Groundtruth](Prediction_vs_Groundtruth.png)

**Attention UNet — Sample Predictions**

| CT Image | Ground Truth | Prediction |
|---|---|---|
| ![s0](Groundtruth_vs_Prediction%20Masks_Attention%20Unet/combined_result_0.png) | | |
| ![s1](Groundtruth_vs_Prediction%20Masks_Attention%20Unet/combined_result_39.png) | | |
| ![s2](Groundtruth_vs_Prediction%20Masks_Attention%20Unet/combined_result_61.png) | | |

---

### Boundary Quality

Overlayed (green = predicted, red = ground truth) vs individual boundaries:

![Boundary Outputs](Boundary%20outputs.png)

![Boundary Outputs 2](Boundary%20outputs_2.png)

![Boundary Outputs 3](Boundary%20outputs_3.png)

---

## Project Structure

```
├── Training_Scripts/          # Training scripts for all 9 models
│   ├── train_UNet.py
│   ├── train_AttentionUNet.py
│   ├── train_UNetplus.py
│   ├── train_unet_3plus.py
│   ├── train_r2unet.py
│   ├── train_resunet.py
│   ├── train_u2net.py
│   ├── train_VNet.py
│   └── train_transunet.py
├── Testing_Scripts/           # Inference and evaluation scripts
│   ├── test_UNet.py
│   ├── test_AttentionUNet.py
│   └── ...
├── Training-Validation Results/
│   ├── *.csv                  # Per-epoch training/validation history
│   └── chart.py               # Chart generation script
├── Test Result/
│   └── *_segmentation_metrics_results_100epochs.csv
├── Weights/
│   ├── att_UNet_100epochs.hdf5
│   └── UNet_plus_100epochs.hdf5
├── images/
│   ├── train_images/
│   └── val_images/
└── masks/
    ├── train_masks/
    └── val_masks/
```

---

## How to Run

### 1. Install Dependencies

```bash
pip install tensorflow keras numpy pandas scikit-image matplotlib opencv-python scipy
```

### 2. Training

```bash
python Training_Scripts/train_AttentionUNet.py
```

Replace the script name with any of the 9 model training scripts.

### 3. Testing / Evaluation

```bash
python Testing_Scripts/test_AttentionUNet.py
```

Results will be saved as CSV files under `Test Result/`.

### 4. Run All Scripts (Linux/Mac)

```bash
bash run_python_scripts.sh
```

---

## Citation

If you use this code or results in your research, please cite this repository:

```
@misc{shafizadeh2024epidural,
  author       = {Behnoud Shafizadeh},
  title        = {9 UNets Fine-tuned on Epidural Brain CT Cases},
  year         = {2024},
  howpublished = {\url{https://github.com/behnoudshafizadeh/9-Unets-finetuned-on-Epidural-Brain-Cases_Project}}
}
```

---

## License

This project is open-source and available under the [MIT License](LICENSE).
