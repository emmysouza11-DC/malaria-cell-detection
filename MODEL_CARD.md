# Model Card — Malaria Cell Detection CNN (Model 2)

## Model details

- **Type:** convolutional neural network for binary image classification (TensorFlow / Keras).
- **Architecture:** 3 convolutional blocks (32, 64, 128 filters, 3 × 3, same padding), each with LeakyReLU (α = 0.1), BatchNormalization, 2 × 2 max pooling and dropout (0.2, 0.3, 0.4); dense layer of 128 units with LeakyReLU, BatchNormalization and dropout 0.5; 2-unit softmax output. About 1.14 M parameters.
- **Training:** Adam optimizer, categorical cross-entropy, batch size 32, up to 30 epochs with early stopping on validation loss (patience 5, best weights restored); 20% of the training set held out for validation.
- **Author:** Emmanuel Ramírez Souza, MIT Professional Education Applied AI and Data Science Program capstone (2026).

## Intended use

- Educational and portfolio demonstration of computer vision on medical images.
- Research prototype for a first-pass screen of pre-segmented single-cell images.

**Out of scope:** clinical diagnosis or treatment decisions; whole-slide or patient-level diagnosis; full microscope fields, cells on light backgrounds, illustrations or renders; images from other stains, species or acquisition setups without re-validation.

**Required input:** one segmented red blood cell on a black background (NIH format). The demo enforces this with an input check.

## Data

- NIH / NLM Malaria dataset: segmented red blood cells from Giemsa-stained thin blood smears (Rajaraman et al., 2018).
- 24,958 training and 2,600 test images, both nearly balanced between classes.
- **Input preprocessing:** resize to 64 × 64, scale to [0, 1], RGB → HSV (hue scaled to [0, 1]), 5 × 5 Gaussian blur. Implemented in `src/preprocess.py`.
- Labels: 0 = uninfected, 1 = parasitized.

## Performance (test set, n = 2,600)

Deployed model (re-trained run, used in the Hugging Face demo):

| Metric | Uninfected | Parasitized |
|---|---|---|
| Precision | 98.8% (1,265 / 1,281) | 97.3% (1,284 / 1,319) |
| Recall | 97.3% (1,265 / 1,300) | 98.8% (1,284 / 1,300) |

Overall accuracy: 98.0%. Confusion matrix: 1,265 true negatives, 35 false positives, 16 false negatives, 1,284 true positives.

The original training run (shown in the notebook outputs) reached 98.5% accuracy with 22 false negatives and 16 false positives. The gap between runs comes from random initialization and shuffling.

## Limitations and risks

- Results vary by about 0.5 pp between training runs; a multi-seed average would give a more reliable estimate.
- The test set was also used to compare and select among four models, so performance may be slightly optimistic.
- All data comes from a single dataset; behavior under different labs, staining quality or microscopes is unknown.
- The dataset has multiple cells per patient; without a patient-level split, train/test leakage cannot be ruled out.
- Out-of-distribution inputs: 7 of 7 web images (microscope fields, a thick smear, illustrations) were labeled parasitized with 93–100% confidence, while 0 of 50 cells cropped from one of those photos onto a black background were. A white background or tripled saturation pushed a healthy cell from 0.7% to 56–61%. The model has no "not a cell" class.
- False negatives (missed infected cells) carry the highest clinical cost; any real use would need a decision threshold chosen with clinicians and validated prospectively.
- The model has not been clinically validated and must not be used for diagnosis.

## Ethical considerations

Automated screening could expand access in low-resource settings, but errors can harm patients. Any deployment should keep a qualified professional in the loop and report performance by data source.
