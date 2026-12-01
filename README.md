# Fashion-MNIST Autoencoder Classification

Manual neural-network implementation for image reconstruction and supervised classification using frozen autoencoder features.

## Experiments
- Hidden width, network depth, activation, learning rate and batch size.
- Validation-based model selection and reconstruction error analysis.
- MLP classifiers on learned 128-dimensional representations.

## Recorded results
Best reported test reconstruction MSE: **0.01598**. Best classifier test accuracy: **85.81%**. Some runs differ in precision and epoch budget, limiting isolated hyperparameter comparisons.

## Run
Obtain the original [Fashion-MNIST IDX files](https://github.com/zalandoresearch/fashion-mnist) and configure the dataset directory in `fashion_mnist.ipynb`. Install its imported dependencies and run all cells. Data and pretrained weights are not included.
