# Results

Everything here comes from one Kaggle run (run 377410981, 2 × NVIDIA T4, 98 minutes in total), tested on
the full official NIH ChestX-ray14 test list (25,596 images, 2,797 patients).

| Path | Contents |
| --- | --- |
| `Group17_ViT_ChestXray_Term_Paper.docx` / `.pdf` | The term paper |
| `comparison/model_comparison.csv` / `.md` | Headline metrics for all three models |
| `comparison/per_disease_auc.csv` | Test ROC-AUC per disease and model (`MEAN` = macro ROC-AUC) |
| `comparison/results.json` | The same summary as JSON, with the run configuration |
| `comparison/metrics_comparison.png` | Grouped bar chart of the headline metrics |
| `comparison/per_disease_auc.png` | Per-disease ROC-AUC bars |
| `comparison/per_disease_roc.png` | ROC curves for each of the 14 diseases |
| `comparison/screening_roc_cm.png` | Screening ROC curves and confusion matrices |
| `comparison/training_curves.png` | Loss and validation macro ROC-AUC per epoch |
| `models/<model>/<model>_test_metrics.json` | All test metrics for one model |
| `models/<model>/<model>_training_history.json` | Configuration and per-epoch train loss, val loss and val macro ROC-AUC |

`<model>` is `vit_b16`, `densenet121` or `mobilenetv2`, the same names `train.py --model` takes.

## How the numbers were produced

- **Thresholds.** Diseases are rare, so a fixed 0.5 cut-off would almost never predict "positive". For each
  disease, the threshold that maximises F1 on the validation set was chosen, then applied unchanged to the test set.
- **Screening.** An image counts as "abnormal" when its highest disease probability passes a threshold
  that was also tuned on validation. This gives the any-disease vs. "No Finding" metrics.
- **Best epoch.** Each model was tested once, using the epoch with the highest validation macro ROC-AUC.

## Not in git

The trained weights (`best_*.pt`, about 380 MB in total) and the raw test probabilities (`test_probs_*.npy`) are too large
for the repository. They are in the Kaggle notebook's **Output** tab. Re-running `train.py` writes them
to `runs/<model>/`, and `compare.py` rebuilds every chart in `comparison/` from them.
