# Malaria Cell Image Classification: CNN vs Transformer Benchmark

A PyTorch benchmark of five pretrained image models for detecting malaria-infected blood cells. EfficientNet-B2, ViT-Small, ResNet-152, DenseNet-201 and Swin-Base were trained and tested on the same 27,558 microscope images from the NIH malaria dataset. The best model, Swin-Base, reached **97.73% test accuracy** (AUC 0.9969).

Course project for Deep Learning, Department of Computer Systems Engineering, Sukkur IBA University.

## Results

All numbers come from the held-out test set (5,512 images) and are saved in `results/comprehensive_results.csv`.

| Model | Accuracy | AUC | F1 | Sensitivity | Specificity | Training time (min) |
|---|---|---|---|---|---|---|
| Swin-Base | 0.9773 | 0.9969 | 0.9772 | 0.9721 | 0.9826 | 63.8 |
| ViT-Small | 0.9728 | 0.9968 | 0.9726 | 0.9670 | 0.9786 | 27.6 |
| EfficientNet-B2 | 0.9710 | 0.9962 | 0.9708 | 0.9663 | 0.9757 | 28.8 |
| DenseNet-201 | 0.9340 | 0.9813 | 0.9325 | 0.9129 | 0.9550 | 38.5 |
| ResNet-152 | 0.9338 | 0.9755 | 0.9334 | 0.9274 | 0.9401 | 40.6 |

Key findings:

- The three top models are within 0.6 percentage points of each other. DenseNet-201 and ResNet-152 trail by about 4 points.
- EfficientNet-B2 is the practical pick. It has 9.2M parameters (Swin-Base has 87.8M) and loses only 0.6 points of accuracy.
- DenseNet-201 and ResNet-152 miss more infected cells (sensitivity 0.91 and 0.93 against 0.97). For a screening tool, missed infections are the costlier error.

## Dataset

[Cell Images for Detecting Malaria](https://www.kaggle.com/datasets/iarunava/cell-images-for-detecting-malaria) (NIH, via Kaggle). It has 27,558 PNG images, split evenly between `Parasitized` and `Uninfected` cells.

The split is stratified: 72% train (19,841), 8% validation (2,205) and 20% test (5,512). The random seed is 42.

## Method

- **Models:** EfficientNet-B2, ResNet-152 and DenseNet-201 from torchvision; ViT-Small and Swin-Base from `timm`. All start from ImageNet weights.
- **Transfer learning:** the pretrained backbone is frozen and only the final classification layer (one output logit) is trained. For DenseNet-201 that is 1,921 trainable parameters out of 18.1M.
- **Augmentation (train only):** random resized crop, horizontal and vertical flips, rotation up to 15 degrees, color jitter, small affine shifts and Gaussian blur. Images are resized to 224x224 and normalised with ImageNet statistics.
- **Training:** AdamW (learning rate 3e-4, weight decay 1e-4), BCEWithLogitsLoss, cosine annealing with 2 warmup epochs, up to 15 epochs with early stopping (patience 4), gradient clipping at 1.0 and mixed precision.
- **Metrics:** accuracy, AUC, precision, recall, F1, sensitivity and specificity, plus confusion matrices and ROC curves for every model.

## Repository structure

```
.
├── malaria-cell-image-classification.ipynb   # full pipeline: data, training, evaluation, plots
├── results/
│   ├── comprehensive_results.csv             # test metrics for all five models
│   ├── benchmark_summary.txt                 # dataset, configuration and top-3 summary
│   └── densenet201_summary.txt               # example model architecture summary
├── figures/                                  # training curves, confusion matrices, ROC curves
├── report/
│   └── Deep_Learning_Project_Report.pdf      # full written report
└── README.md
```

## How to run

1. Open the notebook on Kaggle and add the dataset above as an input. The notebook reads it from `/kaggle/input/datasets/iarunava/cell-images-for-detecting-malaria/cell_images`.
2. Turn on a GPU (the notebook was run on a single NVIDIA GPU).
3. Run all cells. Figures, metrics and the results CSV are written to `/kaggle/working/outputs`.

To run it locally, change `DATASET_PATH` in the first code cell and install the requirements:

```bash
pip install torch torchvision timm scikit-learn pandas numpy matplotlib seaborn pillow tqdm tensorboard torchinfo
```

## Limitations

- The dataset is perfectly balanced. Real screening populations are not, so precision would drop at realistic infection rates.
- All images come from one source with consistent staining. The models were not tested on other malaria datasets.
- Only the classification head was trained. Fine-tuning deeper layers may change the ranking, especially for DenseNet-201 and ResNet-152.
- No interpretability analysis (such as Grad-CAM) was done.

## Authors

Muhammad Faizan Anjum Shah and Zahum Abbas, Sukkur IBA University.

## Acknowledgements

NIH for the dataset, the Kaggle dataset uploader (iarunava), and the PyTorch, torchvision and `timm` maintainers.
