# Model files

Not stored in git. Download from the Kaggle notebook's **Output** tab ("Download notebook output") and put here:

- `best_ViT-B_16.pt`, `best_DenseNet-121.pt`, `best_MobileNetV2.pt`: best-epoch weights (load with `timm.create_model(<id>, num_classes=14)` then `load_state_dict`)
- `test_probs_ViT-B_16.npy`, `test_probs_DenseNet-121.npy`, `test_probs_MobileNetV2.npy`: test-set probabilities, shape (25596, 14)
