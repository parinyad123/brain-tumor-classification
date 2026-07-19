# Brain Tumor Classification with Deep Learning (VGG-19)

Classifying brain tumors from MRI scans into **4 classes** — *glioma*, *meningioma*, *pituitary*, and *no tumor* — using transfer learning. Several CNN architectures were compared, with a fine-tuned **VGG-19** achieving the best result at **~91% test accuracy**.

> 🧠 **Mini project from Brain Code Camp — [BrainCode101](https://braincode101.github.io/)**
> BrainCode101 is a programming-skills development program aimed at understanding the
> relationship between behavior and brain signals through mathematical modeling and
> artificial intelligence. It is run by a consortium of neuroscience and AI researchers from
> **Chulalongkorn University**, **Mahidol University**, **King Mongkut's University of Technology
> Thonburi (KMUTT)**, and the **National Nanotechnology Center (NANOTEC)**.

📖 Read the full write-up on Medium: **[Deep Learning-Based Brain Tumor Classification Using VGG-19 and MRI](https://medium.com/@parinya.dg/deep-learning-based-brain-tumor-classification-using-vgg-19-and-mri-7ab8769c3ec4)** *(by Parinya Duangklang)*

---

## 🏆 Results

The final model (VGG-19, trained for 50 epochs) evaluated on the held-out test set (972 images):

| Metric | Score |
|---|:---:|
| **Test Accuracy** | **0.909 (≈ 91%)** |
| Precision (weighted) | 0.92 |
| Recall (weighted) | 0.91 |
| F1-score (weighted) | 0.91 |

## 📊 Model Comparison

| Model | Epochs | Val / Test Result | Status |
|---|:---:|---|---|
| **VGG-19** ⭐ | 50 | **Test Acc 0.909** | Final model — best performer |
| EfficientNetB3 (baseline) | 10 | val ~1.0* | Short experiment (tiny val batch) |
| EfficientNetB3 (standardized) | 10 | val 0.63 | Underfit |
| ResNet50 | 30 | val 0.63 | Completed, weaker result |
| EfficientNetB0 | 3 / 10 | acc ~0.24 | Not completed (preprocessing issue) |

\* Unreliable — validation batch was very small.

> A detailed breakdown — including **why EfficientNetB0 failed to learn** (a `rescale=1./255` vs. built-in EfficientNet preprocessing pitfall) — is in **[Model_Comparison_Summary.md](Model_Comparison_Summary.md)**.

---

## 📂 Dataset

**Raw data:** [MRI Scans: Brain Tumor Image Dataset (Kaggle)](https://www.kaggle.com/datasets/josshhh/mri-scans-brain-tumor-image-dataset/data?select=brain_tumor)

7,027 brain MRI images across 4 classes (*glioma, meningioma, pituitary, notumor*). After removing 319 duplicate images and balancing the classes, the final dataset contained **6,480 images (1,620 per class)**, split 70/15/15 into train/validation/test.

> The dataset is **not** included in this repository (see `.gitignore`). Download it from the Kaggle link above to reproduce the notebooks.

---

## 📁 Project Structure

```
brain-tumor-classification/
├── notebooks/
│   ├── 01_data_preprocessing.ipynb   # Crop & resize MRI images
│   ├── 02_train_vgg19.ipynb          # Train the final VGG-19 model
│   ├── 03_evaluation.ipynb           # Evaluate on test set (metrics, confusion matrix)
│   └── experiments/                  # Architecture comparison runs
│       ├── train_efficientnetb3_baseline.ipynb
│       ├── train_efficientnetb3_standardized.ipynb
│       ├── train_efficientnetb0.ipynb
│       └── train_resnet50.ipynb
├── Model_Comparison_Summary.md       # Detailed model comparison & analysis
├── requirements.txt
└── README.md
```

## 🔬 Pipeline

1. **Data Preprocessing** — crop each MRI to the brain region and resize.
2. **Training** — transfer learning from ImageNet weights; compared VGG-19, ResNet50, and EfficientNet (B0/B3).
3. **Evaluation** — accuracy, precision/recall/F1, and confusion matrix on the test set.

## ▶️ How to View / Run

These notebooks were developed on **Google Colab** with the dataset stored on **Google Drive**, so paths are Colab/Drive-specific.

- **To view results:** open any notebook directly on GitHub — all outputs (metrics, plots, confusion matrix) are saved inline, so you can review everything **without running anything**.
- **To re-run:** open in Google Colab, mount your Google Drive, and update the dataset paths to point to your own copy of the MRI dataset.

Dependencies are listed in [requirements.txt](requirements.txt).

## 🚀 Future Work

- **Grad-CAM visualization** — add explainability by highlighting the MRI regions the model focuses on when making a prediction *(in progress, not yet included in this release)*.
- Improve the EfficientNet runs with the correct preprocessing pipeline.
- Hyperparameter tuning and additional data augmentation.
