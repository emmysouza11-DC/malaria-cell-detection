# Malaria Cell Detection — CNN Image Classifier

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow)
![Task](https://img.shields.io/badge/Task-Binary%20image%20classification-informational)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)
[![Live demo](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20demo-Hugging%20Face%20Spaces-yellow)](https://huggingface.co/spaces/emmysouza11-DC/malaria-cell-detection)

A compact convolutional neural network that classifies segmented red blood cells from thin blood smears as **parasitized** or **uninfected**, reaching **98.0–98.5% accuracy on 2,600 held-out test images** across two independent training runs.

**Try it:** [live demo on Hugging Face Spaces](https://huggingface.co/spaces/emmysouza11-DC/malaria-cell-detection). Upload a cell image or use one of the examples.

Capstone project of the **MIT Professional Education Applied AI and Data Science Program** (May–Sep 2026).

| Metric (test set, n = 2,600) | Original run | Re-trained run (deployed in the demo) |
|---|---|---|
| Accuracy | **98.5%** (2,562 / 2,600) | **98.0%** (2,549 / 2,600) |
| Recall — parasitized | **98.3%** (22 missed of 1,300) | **98.8%** (16 missed of 1,300) |
| Precision — parasitized | **98.8%** (1,278 / 1,294) | **97.3%** (1,284 / 1,319) |
| False alarms on healthy cells | **16** of 1,300 (1.2%) | **35** of 1,300 (2.7%) |

Both runs use the same architecture, data and code; the difference comes from random weight initialization and data shuffling. The notebook outputs show the original run.

---

## Why it matters

Malaria is caused by *Plasmodium* parasites that infect and destroy red blood cells. Diagnosis usually depends on a trained technician reading blood smears under a microscope: slow, labor-intensive and hard to scale in rural, high-incidence regions where specialists are scarce. An accurate image classifier can act as a fast, consistent first screen or second opinion.

**Questions addressed**

1. Can a model separate infected from uninfected cells with high accuracy?
2. What visual signal differentiates them?
3. Which errors does the model make, and which matter most clinically?

## Data

- **Source:** NIH / NLM Malaria dataset of segmented cells from Giemsa-stained thin blood smears (27,558 images), also available as [TensorFlow Datasets `malaria`](https://www.tensorflow.org/datasets/catalog/malaria). Citation: Rajaraman et al. (2018).
- **Split used:** 24,958 training images (12,582 parasitized / 12,376 uninfected) and 2,600 test images (1,300 / 1,300).
- **Input:** images resized to 64 × 64 × 3. Quality audit: no missing values, no blank images, no duplicates.
- The dataset is **not included** in this repository; download it from the source above.

![Sample training cells](reports/figures/sample_cells.png)

## Approach

**1. Exploratory analysis.** Averaging all images per class produces nearly identical "mean cells": the parasite spots are local and unaligned, so they cancel out. Per-channel intensities show parasitized cells are darker in the green (−0.034) and blue (−0.025) channels, so **color is the main signal**.

**2. Preprocessing.** Pixel scaling to [0, 1] → **RGB to HSV** conversion to separate color (hue) from brightness → light 5 × 5 Gaussian blur to reduce border and capture noise.

**3. Four models compared**

| Model | Architecture | Test accuracy | Takeaway |
|---|---|---|---|
| Base CNN | 3 conv blocks (32-64-128), ReLU, 1 dropout layer | 98.0% | Overfits: validation loss rose from 0.061 (epoch 5) to 0.154 (epoch 20) while training loss kept falling |
| **Model 2 (final)** | 3 conv blocks + BatchNorm, LeakyReLU, graduated dropout 0.2→0.5, early stopping | **98.5%** (98.0% on re-training) | Train and validation curves track closely: the gain is generalization, not just accuracy |
| Model 3 | Model 2 + data augmentation (rotation, flips, zoom, shifts) | 98.4% | No improvement: the model was already saturated |
| VGG16 (transfer learning) | Frozen ImageNet backbone + dense head | 81.7% | ImageNet weights were learned on RGB, but the pipeline feeds HSV; 64 × 64 inputs also leave only a 2 × 2 feature map |

## Results

<p>
  <img src="reports/figures/cm_model2.png" alt="Confusion matrix, Model 2, original run" width="45%">
  <img src="reports/figures/cm_model2_retrained.png" alt="Confusion matrix, Model 2, re-trained run" width="45%">
</p>

*Left: original run. Right: re-trained run deployed in the demo.*

**Base model vs. final model — training curves**

![Base CNN curves](reports/figures/curves_base.png)
![Model 2 curves](reports/figures/curves_model2.png)

**Clinical reading of the errors.** A false negative (an infected cell called healthy) is the costliest error, because it can leave a patient untreated. Across the two runs the model misses 16–22 of 1,300 infected cells and raises 16–35 false alarms on 1,300 healthy cells. The deployed model makes the clinically safer trade-off: fewer missed infections (16) at the cost of more false alarms (35), which a technician can rule out with a second look.

## Limitations

- **Differences between models are within run-to-run variance.** The base CNN, Model 2 and Model 3 differ by about 0.5 pp, the same size as the gap between two training runs of Model 2. Model 2's real advantage is stable training without overfitting, not a higher score.
- **Model selection used the test set.** All four models were compared on the same 2,600 test images, so the reported accuracy may be slightly optimistic. A separate hold-out set would give an unbiased estimate.
- **Single data source.** All images come from one dataset and one acquisition setup. Performance on smears from other labs, stains or microscopes is unknown.
- **Possible patient overlap.** The dataset contains many cells per patient; if the same patient appears in both train and test, results can be inflated. A patient-level split would be stricter.
- **Cell-level, not patient-level.** The model classifies pre-segmented single cells; a real screening tool would also need cell segmentation and a patient-level decision rule.
- **Not a medical device.** This is an educational project and has not been clinically validated.

## Next steps

- Transfer learning **with RGB inputs** and fine-tuning of deeper layers (e.g., EfficientNet, ResNet).
- Patient-level train/validation/test split and external validation on images from another source.
- Explainability (Grad-CAM) to confirm the model focuses on the parasite.
- Average results over several seeds and report a confidence interval.

## Repository structure

```
malaria-cell-detection/
├── notebooks/
│   └── malaria_detection.ipynb   # Full analysis: EDA, preprocessing, 4 models, evaluation
├── src/
│   └── preprocess.py             # Same preprocessing as training, reused by the demo
├── app/
│   ├── app.py                    # Gradio demo (upload a cell image, get a prediction)
│   └── requirements.txt
├── reports/
│   ├── Malaria_Detection_Presentation.pdf
│   └── figures/
├── models/                       # Trained weights go here (not versioned)
├── MODEL_CARD.md
└── requirements.txt
```

## How to run

```bash
git clone https://github.com/emmysouza11-DC/malaria-cell-detection
cd malaria-cell-detection
pip install -r requirements.txt
jupyter notebook notebooks/malaria_detection.ipynb
```

The notebook was developed in Google Colab (GPU). Update the dataset path in the "Let us load the data" section. The last cell saves the final model to `models/malaria_cnn_model2.keras`, which the demo uses:

```bash
pip install -r app/requirements.txt
python app/app.py
```

## Author

**Emmanuel Ramírez Souza** · Business Engineering student (Universidad de Guadalajara) · Applied AI & Data Science (MIT Professional Education)
[LinkedIn](https://www.linkedin.com/in/emmanuel-souza-ab9259341/) · [GitHub](https://github.com/emmysouza11-DC)

**Dataset citation:** Rajaraman S., Antani S. K., Poostchi M., et al. (2018). *Pre-trained convolutional neural networks as feature extractors toward improved malaria parasite detection in thin blood smear images.* PeerJ 6:e4568.

---

<details>
<summary><b>Resumen en español</b></summary>

Red neuronal convolucional que clasifica células rojas segmentadas de frotis sanguíneos como **parasitadas** o **no infectadas**. El modelo final alcanza entre **98.0% y 98.5% de exactitud** en 2,600 imágenes de prueba en dos entrenamientos independientes. El modelo publicado en la [demo](https://huggingface.co/spaces/emmysouza11-DC/malaria-cell-detection) detecta 1,284 de 1,300 células infectadas (16 no detectadas) y genera 35 falsas alarmas en 1,300 células sanas.

- El análisis exploratorio mostró que el color es la señal principal; por eso las imágenes se convierten de RGB a HSV.
- Se compararon 4 modelos. El modelo 2 (BatchNorm, LeakyReLU y dropout progresivo) eliminó el sobreajuste del modelo base. El aumento de datos no mejoró el resultado, y VGG16 con transfer learning quedó en 81.7% porque sus pesos se entrenaron con imágenes RGB.
- Limitaciones: la selección de modelo usó el mismo conjunto de prueba, todos los datos vienen de una sola fuente y no es una herramienta clínica.

Proyecto final del Applied AI and Data Science Program de MIT Professional Education (mayo–septiembre 2026).
</details>
