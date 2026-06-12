# CIFAR-10 Image Classification with CNN

This project trains a convolutional neural network to classify images from the CIFAR-10 dataset into 10 categories. It was built as part of a Neural Networks and Deep Learning module, with a custom architecture, a training schedule with warmup and cosine annealing, and CutMix augmentation. The best model reaches 94.69% test accuracy after 200 epochs.

## What's in this repo

- `CIFAR10_ImageClassification.ipynb` – the full notebook, including data loading, model definition, training loop, and result plots.
- `PROJECT_REPORT.md` – a write-up explaining the pipeline step by step and discussing the results.
- `requirements.txt` – Python packages needed to run the notebook.

## Dataset

CIFAR-10 contains 60,000 colour images of size 32x32, split into 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). 50,000 images are used for training and 10,000 for testing. The notebook downloads the dataset automatically through `torchvision.datasets.CIFAR10`, so no manual download is needed.

## Setup

Clone the repo and install the dependencies:

```bash
git clone https://github.com/<your-username>/cifar10-image-classification.git
cd cifar10-image-classification
pip install -r requirements.txt
```

A GPU is recommended for training, since the full run is 200 epochs. The notebook falls back to CPU automatically if no GPU is available, but training will be much slower.

## Running the notebook

Open the notebook with Jupyter:

```bash
jupyter notebook CIFAR10_ImageClassification.ipynb
```

Run the cells in order. The dataset downloads on first run (around 170MB). Training for the full 200 epochs takes several hours on a GPU. The notebook saves the best model as `best_model.pth` and the result plots as `training_plots.png`.

## Model architecture

The network is built from a stem layer followed by four custom blocks (B1-B4) and an output block:

- **Stem**: a single conv + batch norm + ReLU layer that lifts the 3-channel input to 64 channels.
- **Intermediate blocks (B1-B4)**: each block runs several convolutions with different kernel sizes on the same input, then combines their outputs using weights produced by a small fully connected layer. Residual connections are used where the input and output channel sizes match.
- **MaxPool** layers between blocks reduce the spatial size at each stage.
- **Output block**: averages the feature maps across spatial dimensions and passes the result through fully connected layers to produce the 10 class scores.

The model has about 8 million trainable parameters.

## Training setup

- Optimiser: SGD with momentum 0.9, weight decay 5e-4, and Nesterov momentum
- Learning rate: linear warmup over 5 epochs, then cosine annealing down to a small minimum over the remaining 195 epochs
- Loss: cross entropy, with label smoothing on clean batches and plain cross entropy on CutMix batches
- Augmentation: random crop, random horizontal flip, colour jitter, and CutMix (applied to half of the training batches)
- Gradient clipping with max norm 1.0

## Results

The model reached a best test accuracy of 94.69% after 200 epochs. Training accuracy and test accuracy are tracked per epoch, and training loss is tracked per batch. See `PROJECT_REPORT.md` for a more detailed discussion of how accuracy progressed over training and what the results suggest about the model.

## License

Add a license file if you want others to be able to reuse this code (for example, the MIT license is a common permissive choice).
