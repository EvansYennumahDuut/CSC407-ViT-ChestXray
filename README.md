# Vision Transformers for Early Disease Detection in Chest X-rays

**CSC 407 – AI Essentials · Group 17**
Tang Angela · Dari Samawu Bakunwali · Abubakarik Illias Karinyao · Zuleiha Seidu · Alhassan Mohammed

We compare a Vision Transformer (**ViT-B/16**) with two CNNs, **DenseNet-121** and **MobileNetV2**,
for detecting 14 thoracic diseases on the **NIH ChestX-ray14** dataset, using accuracy, precision,
recall, F1-score and ROC-AUC.

## Results (test set, 25,596 images)

| Metric | ViT-B/16 | DenseNet-121 | MobileNetV2 |
| --- | --- | --- | --- |
| Macro ROC-AUC (14 diseases) | 0.786 | **0.789** | 0.714 |
| Macro F1 | 0.289 | **0.290** | 0.216 |
| Screening ROC-AUC (any disease) | **0.707** | 0.699 | 0.660 |
| Screening recall | **0.935** | 0.915 | 0.915 |
| Parameters (M) | 85.8 | 7.0 | **2.2** |
| Inference, 1 image (ms) | 14.9 | 15.6 | **5.4** |

DenseNet-121 and ViT-B/16 tie on diagnostic accuracy (each wins 7 of 14 diseases); ViT-B/16 is the best
screener; MobileNetV2 is the smallest and fastest. Full results: [`03_Results/`](03_Results/).

## Repository layout

```
01_Paper/      Term paper (Word and PDF)
02_Notebook/   Kaggle notebook with outputs (.ipynb to run, .html to read)
03_Results/    results_summary.csv, results_per_disease_auc.csv, results.json
04_Figures/    All figures produced by the notebook
05_Models/     Trained weights and test predictions (not in git, see below)
```

## Reproducing

1. On Kaggle, create a notebook and upload `02_Notebook/vit_chestxray_notebook.ipynb`.
2. **Add data** → `nih-chest-xrays/data`.
3. **Settings → Accelerator → GPU T4 x2** and **Internet → On** (needs a phone-verified Kaggle account).
4. **Save Version → Save & Run All (Commit)**. Run time is about 1.5–2 hours.

Packages are listed in [`requirements.txt`](requirements.txt); the Kaggle GPU image already includes them.

## Model weights

`best_*.pt` (about 380 MB in total) and `test_probs_*.npy` are too large for a normal git repository and
are excluded by `.gitignore`. Download them from the Kaggle notebook's **Output** tab and place them in
`05_Models/`, or attach them to a GitHub Release.

## Run details

- Kaggle run 377410981 · 2 × NVIDIA T4 · 98 minutes in total
- Split: official patient-wise test list; train 40,000 / validation 5,000 sampled from the train/val list
- 224 × 224 input, ImageNet-pretrained weights, AdamW + one-cycle schedule, 5 epochs, mixed precision
