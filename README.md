# Vision Transformers for Early Disease Detection in Chest X-rays

**CSC 407 – AI Essentials · Group 17**

This project compares a Vision Transformer (**ViT-B/16**) with two convolutional networks, **DenseNet-121** and
**MobileNetV2**. Each model detects 14 thoracic diseases on the **NIH ChestX-ray14** dataset. All three are
fine-tuned from ImageNet weights in the same pipeline and scored on accuracy, precision, recall, F1-score and ROC-AUC.

## Results

Test set: the official NIH test list, 25,596 images from patients the models never saw during training.

| Metric | ViT-B/16 | DenseNet-121 | MobileNetV2 |
| --- | ---: | ---: | ---: |
| Macro ROC-AUC (14 diseases) | 0.786 | **0.789** | 0.714 |
| Macro precision | **0.256** | 0.255 | 0.178 |
| Macro recall | 0.360 | 0.350 | **0.361** |
| Macro F1 | 0.289 | **0.290** | 0.216 |
| Label-wise accuracy | 0.878 | **0.885** | 0.824 |
| Screening ROC-AUC (any disease) | **0.707** | 0.699 | 0.660 |
| Screening recall | **0.935** | 0.915 | 0.915 |
| Screening F1 | **0.779** | 0.773 | 0.763 |
| Parameters (M) | 85.8 | 7.0 | **2.2** |
| Training time, 5 epochs (min) | 20.6 | 32.4 | **15.2** |
| Inference, 1 image (ms) | 14.9 | 15.6 | **5.4** |

- **DenseNet-121 and ViT-B/16 are tied on diagnosis.** Their macro ROC-AUCs are 0.003 apart, and each model is best on
  7 of the 14 diseases.
- **ViT-B/16 is the best screener.** It has the highest any-disease ROC-AUC, and it catches 93.5% of abnormal X-rays.
- **MobileNetV2 is the cheapest.** It is 39 times smaller than the ViT and about 3 times faster, at a cost of roughly 0.07 macro ROC-AUC.
- Precision is low for every model. This is expected for rare findings: thresholds were tuned for F1, so the models
  flag more images than strictly necessary.

![Model comparison](results/comparison/metrics_comparison.png)
![Per-disease ROC-AUC](results/comparison/per_disease_auc.png)
![Screening ROC and confusion matrices](results/comparison/screening_roc_cm.png)
![Training curves](results/comparison/training_curves.png)

The full write-up is the term paper, [`results/Group17_ViT_ChestXray_Term_Paper.pdf`](results/Group17_ViT_ChestXray_Term_Paper.pdf).
The individual result files are described in [`results/README.md`](results/README.md).

## What makes the evaluation trustworthy

- **Split by patient, not by image.** The test set is NIH's official test list. Validation images come from the
  train/val list, split by patient ID. `data.py` asserts that no patient appears in two splits.
- **The test set is used once.** Each model's best epoch is picked on validation macro ROC-AUC. Decision thresholds
  are also tuned on validation, then applied unchanged to the test set.
- **Thresholds suit rare labels.** Most diseases have a prevalence of 1–5%, so a fixed 0.5 cut-off would hide the
  differences between models. A per-disease, F1-optimal threshold makes precision, recall and F1 meaningful.
- **Identical pipeline.** All three models share the same data, augmentation, loss, optimiser, schedule and epochs.
  Only the learning rate differs (3e-5 for the ViT, 1e-4 for the CNNs), because transformers fine-tune unstably at higher rates.
- **No horizontal flips.** Flipping would move the heart to the wrong side of the chest.

## Project layout

```
common.py      disease list, seeding, device, parameter count
data.py        load NIH metadata, patient-wise split, image cache, datasets and loaders
models.py      ViT-B/16, DenseNet-121, MobileNetV2 from timm with a 14-output head
train.py       train one model, keep the best epoch, then test it
evaluate.py    threshold tuning, metrics and plots; re-test a saved checkpoint
compare.py     side-by-side tables and charts for every trained model
eda.py         label prevalence and overview figures
notebooks/     the Kaggle notebook that produced the reported results (.ipynb to run, .html to read)
results/       term paper, comparison tables and charts, per-model metrics and training history
docs/images/   dataset overview figures
```

## Quick start

### On Kaggle (how the reported results were made)

1. Create a notebook and upload [`notebooks/CSC407_Group17_ViT_ChestXray_Kaggle.ipynb`](notebooks/CSC407_Group17_ViT_ChestXray_Kaggle.ipynb).
2. **Add Input**: `nih-chest-xrays/data`.
3. **Settings**: Accelerator **GPU T4 x2**, Internet **On**. This needs a phone-verified Kaggle account.
4. **Save Version**, then **Save & Run All**. A full run takes about 1.5–2 hours.

### With the Python scripts

The scripts find the dataset under `/kaggle/input` automatically. Anywhere else, pass `--data-dir` pointing at
the folder that holds `Data_Entry_2017*.csv`, the `images_*/images/` folders, `train_val_list.txt` and `test_list.txt`.

```bash
pip install -r requirements.txt

python eda.py                          # label prevalence and overview figures
python train.py --model vit_b16        # also densenet121, mobilenetv2
python train.py --model densenet121
python train.py --model mobilenetv2
python compare.py                      # tables and charts in runs/comparison/

# re-test a saved model
python evaluate.py --checkpoint runs/vit_b16/best.pt
```

Each run writes to `runs/<model>/`: `best.pt`, `history.json`, `training_curves.png`, `test_metrics.json`,
`test_probs.npy`, `per_disease_auc.csv` and ROC plots. A quick CPU check on a few hundred images:

```bash
python train.py --model mobilenetv2 --train-samples 256 --val-samples 64 --test-samples 64 \
    --epochs 1 --img-size 128 --batch-size 16 --workers 0
```

## Training setup

| Setting | Value |
| --- | --- |
| Data | NIH ChestX-ray14: 112,120 frontal X-rays, 30,805 patients, 14 disease labels |
| Split | Train 40,000 and validation 5,000, sampled from the official train/val list and split by patient; test is the full official list (25,596) |
| Input | 224 × 224, grayscale copied to 3 channels, ImageNet normalisation |
| Augmentation | Random affine (±7°, 5% shift, 0.95–1.05 scale), brightness and contrast jitter 0.1 |
| Weights | ImageNet-pretrained from `timm`: `vit_base_patch16_224.augreg_in21k_ft_in1k`, `densenet121.tv_in1k`, `mobilenetv2_100.ra_in1k` |
| Loss | `BCEWithLogitsLoss` (14 independent yes/no outputs) |
| Optimiser | AdamW, weight decay 0.05; learning rate 3e-5 (ViT) or 1e-4 (CNNs) |
| Schedule | One-cycle, 10% warm-up, cosine decay |
| Epochs, batch | 5 epochs, batch 64, mixed precision, 2 × NVIDIA T4 |
| Model selection | Best validation macro ROC-AUC |

## Limitations

- **Short training on a subset.** The models trained for 5 epochs on 40,000 of the roughly 86,500 train/val images.
  Longer training on all images would probably raise every score. Published ChestX-ray14 models reach about 0.80–0.84 macro ROC-AUC.
- **One run per model.** With no repeated seeds there are no confidence intervals, so a 0.003 ROC-AUC gap is not a real difference.
- **Noisy labels.** NIH extracted the labels from radiology reports with text mining. They are estimated to be
  about 90% accurate, so some "errors" are label mistakes.
- **One dataset, low resolution.** The models were never tested on another hospital's X-rays. Small findings such as
  nodules may need more than 224 × 224 pixels.
- **Not a medical device.** This is a coursework comparison, not a clinical tool.

## Author and group

Maintained by **Evans Yennumah Duut** ([@EvansYennumahDuut](https://github.com/EvansYennumahDuut)), with co-author **Tang Angela**.

CSC 407 Group 17 members: Tang Angela · Dari Samawu Bakunwali · Abubakarik Illias Karinyao · Zuleiha Seidu · Alhassan Mohammed

## Acknowledgements

- NIH Clinical Center for the ChestX-ray14 dataset: Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and
  Benchmarks*, CVPR 2017. The data is hosted on Kaggle as `nih-chest-xrays/data`.
- Pretrained models from [`timm`](https://github.com/huggingface/pytorch-image-models) by Ross Wightman.
- Dosovitskiy et al., *An Image is Worth 16x16 Words*, ICLR 2021 (ViT); Huang et al., *Densely Connected
  Convolutional Networks*, CVPR 2017 (DenseNet); Sandler et al., *MobileNetV2*, CVPR 2018.

## License

The code is released under the [MIT License](LICENSE). The NIH ChestX-ray14 images are not included, and they are
subject to the NIH Clinical Center's own terms of use.
