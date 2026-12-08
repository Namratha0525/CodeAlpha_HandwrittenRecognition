# Handwritten Digit Recognition

CodeAlpha Machine Learning Internship · Task 3

A PyTorch convolutional neural network classifies grayscale images of handwritten digits from 0 to 9. The repository includes the 1,797-image scikit-learn Digits dataset, a trained checkpoint, and the evaluation results.

## Quick start

Tested with Python 3.12. Run these commands from the repository root in an activated virtual environment.

```bash
python -m pip install -r requirements.txt
python predict.py --index 0
python train.py
```

Use `python predict.py --image digit.png` to classify a single centered light digit on a dark background. Inference converts the image to grayscale and resizes it to the checkpoint's input dimensions. Image quality, centering, and the background can affect predictions. The printed confidence is a softmax score.

To try the optional MNIST workflow, run `python train.py --mnist --epochs 10`. TorchVision downloads the dataset on the first run and saves that run's artifacts in `mnist_results/`. Use `python predict.py --model mnist_results/model.pt --image digit.png` to load its checkpoint. The published model and metrics below use the bundled 8×8 Digits data.

## How it was evaluated

Pixel values are scaled from 0–16 to 0–1. A stratified split with seed 42 reserves 360 samples for testing. The remaining samples are split into 1,221 training images and 216 validation images. The CNN uses two convolutional layers, pooling, and a 10-class linear output. It trains for 25 epochs with Adam and cross-entropy. The checkpoint comes from the first epoch with the highest validation accuracy.

| Metric | Result |
| --- | ---: |
| Selected epoch | 20 of 25 |
| Best validation accuracy | 99.54% |
| Held-out test accuracy | 97.78% (352/360) |
| Held-out macro F1 | 97.74% |

[Full metrics](metrics.json) · [Confusion matrix](confusion.png) · [Saved checkpoint](model.pt)

![Training loss and validation accuracy by epoch](learning_curve.png)

## Dataset attribution

Alpaydin, E., & Kaynak, C. (1998). *Optical Recognition of Handwritten Digits*. UCI Machine Learning Repository. [DOI](https://doi.org/10.24432/C50P49) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The bundled [digits.npz](digits.npz) serializes the 8×8 images and class labels from scikit-learn's 1,797-sample subset.
