# Fashion-MNIST Autoencoder and MLP Classification

A two-stage representation learning pipeline using an unsupervised autoencoder and a supervised MLP classifier. Forward propagation, gradients and parameter updates are implemented manually with PyTorch CPU tensors, without autograd or prebuilt neural-network layers.

## Dataset

[Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist): 28 × 28 grayscale images across 10 classes. The original training set is stratified into 50,000 training and 10,000 validation images, with 10,000 independent test images. Inputs are flattened to 784 features and normalized.

## Methodology

1. Train autoencoders using MSE reconstruction loss.
2. Compare hidden width, depth, activation, learning rate and batch size.
3. Select the best autoencoder using validation MSE.
4. Freeze the encoder and train MLP classifiers on its 128-dimensional representations.

Best recorded autoencoder: `784 → 128 → 784`, ReLU hidden activation, sigmoid output, LR 0.01, batch size 1, 50 epochs.

## Autoencoder results

| Configuration | Validation MSE | Test MSE |
|---|---:|---:|
| 64 hidden units, sigmoid | 0.073802 | 0.073129 |
| 128 hidden units, sigmoid | 0.063956 | 0.063350 |
| Three hidden layers, sigmoid | 0.087198 | 0.086522 |
| Five hidden layers, sigmoid | 0.087432 | 0.086756 |
| 128 hidden units, ReLU | 0.042103 | 0.041741 |
| ReLU, LR 0.01, selected run | **0.016133** | **0.015983** |

## Classification results

Both MLPs use frozen encoder features, softmax, cross-entropy, learning rate 0.05 and batch size 128.

| Hidden units | Validation cross-entropy | Test accuracy |
|---|---:|---:|
| 64 | 0.378488 | 84.93% |
| 128 | 0.361992 | **85.81%** |

## Getting started

Download the four compressed IDX files from the official dataset repository and place them in `fashion_mnist_data/`. Install PyTorch, NumPy, Matplotlib and Jupyter, then run [fashion_mnist.ipynb](fashion_mnist.ipynb). Data and trained weights are not included.

## Limitations

Some learning-rate runs differ in numerical precision and epoch budget. Batch-size comparisons also differ in parameter-update counts. No repeated-seed uncertainty or matched raw-pixel baseline was reported.

## Recorded results visualization

![Recorded experiment comparison](figures/recorded_results.svg)

## Dataset configuration and validation checks

Set `PROJECT_DATA_DIR` to the directory containing the input data; `data/` is the standard location (legacy paths remain supported where applicable). Run from the repository root.

```bash
pip install -r requirements.txt
python -m pytest -q
```

Tests validate notebook syntax and selected numerical/model behavior without full dataset training.
