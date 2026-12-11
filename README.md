Comparative experimental study of four Deep Learning architectures (**Custom CNN**, **VGG16**, **ResNet50**, and **Vision Transformer ViT-B/16**) evaluated under **From Scratch** and **ImageNet Fine-Tuning** strategies on the **HAM500** dermatoscopic skin lesion dataset (7 classes).

> **Context:** Master WISD (*Web Intelligence & Data Science*) — Module *Exploration intelligente des images par DL* (FSDM, USMBA Fez).  
> **Full Technical Report:** [`report/Rapport.pdf`](report/Rapport.pdf)

---

## Key Highlights

- **Leakage-free splitting:** `StratifiedGroupKFold` grouped by `lesion_id` (`seed=42`) into **64% Train (317) / 16% Val (82) / 20% Test (101)** so duplicate photographs of the same lesion never span across splits.
- **Severe class imbalance:** `nv` (melanocytic nevi) accounts for **66.4%** of the dataset (**73.3%** of the test set). Models are ranked primarily on **Macro F1-score** rather than raw accuracy.
- **Best model:** **ViT-B/16 (Fine-Tuning)** achieves **0.822 Accuracy** and **0.445 Macro F1**, nearly doubling ViT From Scratch (`0.232`).
- **Clinical limitation:** None of the 7 configurations detected test-set melanomas (`mel`), highlighting the need for class weighting, data augmentation, and full HAM10000 scaling before clinical use.

---

## Experimental Results (Test Set — 101 Images)

*Macro metrics are computed across the 6 classes present in the test split (`df` has 0 test samples due to having only 5 images total).*

| Configuration | Strategy | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) | Training Time | Parameters |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Majority Baseline (`nv`)* | *Reference* | *0.733* | *0.122* | *0.167* | *0.141* | *—* | *—* |
| Custom CNN | From Scratch | 0.733 | 0.122 | 0.167 | 0.141 | 35 s | 0.6 M |
| VGG16 | From Scratch | 0.733 | 0.122 | 0.167 | 0.141 | 49 s | 14.8 M |
| VGG16 | Fine-Tuning | 0.713 | 0.191 | 0.252 | 0.210 | 99 s | 14.8 M |
| ResNet50 | From Scratch | 0.792 | 0.419 | 0.307 | 0.335 | 80 s | 23.8 M |
| ResNet50 | Fine-Tuning | 0.743 | 0.181 | 0.182 | 0.167 | 52 s | 23.8 M |
| ViT-B/16 | From Scratch | 0.752 | 0.207 | 0.274 | 0.232 | 184 s | 85.8 M |
| **ViT-B/16** | **Fine-Tuning** | **0.822** | **0.446** | **0.446** | **0.445** | **155 s** | **85.8 M** |

---

## Training Protocol

- **Framework & Hardware:** PyTorch on Google Colab (NVIDIA Tesla T4 GPU)
- **Input Size:** `224 × 224` RGB (ImageNet normalization for VGG16, ResNet50, ViT-B/16)
- **Shared Classifier Head (CNN / VGG16 / ResNet50):** `GlobalAvgPool → Dense(128, ReLU) → Dropout(0.5) → Dense(7)`
- **Optimizer & Loss:** `Adam`, `nn.CrossEntropyLoss`
- **Batch Size & Stopping:** Batch size `16`, max `30` epochs, Early Stopping (`patience=5` on validation loss)
- **Learning Rates:** `1e-3` (Custom CNN), `1e-4` (From Scratch), `1e-5` (Fine-Tuning)
- **Reproducibility:** Fixed `SEED = 42` with deterministic cuDNN settings

---

## Repository Structure

```text
├── data/
│   └── HAM500_metadata.csv          # Lesion metadata and labels (500 images, 7 classes)
├── notebooks/
│   └── atelier_03_complet.ipynb     # End-to-end training, evaluation & visualization notebook
├── report/
│   └── Rapport.pdf                  # Full 29-page LaTeX experimental report & analysis
├── results/
│   └── resultats.json               # Saved test metrics, histories, and predictions
├── requirements.txt
└── README.md