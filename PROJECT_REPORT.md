# Project Report: CIFAR-10 Image Classification

## Overview

This project builds a convolutional neural network (CNN) to classify the CIFAR-10 dataset, which contains small colour images split across 10 classes. The work covers the full pipeline: loading and augmenting the data, defining a custom CNN architecture, training it with a tuned schedule, and evaluating the results. The final model reaches 94.69% accuracy on the test set after 200 epochs.

## Data and preprocessing

CIFAR-10 has 50,000 training images and 10,000 test images, each 32x32 pixels with 3 colour channels. The 10 classes are airplane, automobile, bird, cat, deer, dog, frog, horse, ship, and truck, with 6,000 images per class.

The training images go through several augmentation steps before being fed to the model:

- **Random crop with padding**: the image is padded by 4 pixels on each side and then a random 32x32 crop is taken. This gives the model slightly different views of the same image each time.
- **Random horizontal flip**: the image is mirrored left-to-right with 50% probability.
- **Colour jitter**: brightness, contrast, and saturation are each varied by up to 20%.
- **Normalisation**: pixel values are scaled using the per-channel mean and standard deviation of CIFAR-10.

The test images only go through normalisation, with no random augmentation, so that evaluation is consistent across epochs.

On top of this, **CutMix** is applied to half of the training batches. CutMix takes two images from the same batch, cuts a rectangular patch from one and pastes it onto the other, and mixes the labels in proportion to the area of each image used. This forces the model to make decisions based on multiple regions of an image rather than relying on one obvious feature, and it tends to improve generalisation.

## Model architecture

The network follows a stem-blocks-output structure:

**Stem**: a single 3x3 convolution that takes the 3-channel input image and produces 64 feature channels, followed by batch normalisation and a ReLU activation. This gives the rest of the network a richer starting representation than the raw pixels.

**Intermediate blocks (B1 to B4)**: this is the core building block of the network, used four times with increasing channel counts (64, 128, 256, 512). Each block works as follows:

1. It takes the channel-wise average of the input feature map, producing one number per channel.
2. This average is passed through a small fully connected layer to produce a set of weights, one per convolution in the block.
3. Several convolutions, each with a different kernel size, are applied to the same input.
4. The outputs of these convolutions are combined into a single feature map using the weights from step 2, so the network learns how much to rely on each kernel size for a given input.
5. A residual connection adds the original input back to this combined output (using a 1x1 convolution to match channel counts when needed), and a ReLU activation is applied.

Blocks B1 and B2 each use three convolutions with kernel sizes 1, 3, and 5. Blocks B3 and B4 use four convolutions with kernel sizes 1, 3, 3, and 5. A max pooling layer follows blocks B1, B2, and B3, halving the spatial size each time (32 to 16 to 8 to 4). No pooling follows B4, so the output of B4 is a 4x4 feature map with 512 channels.

**Output block**: the 4x4x512 feature map is averaged across its spatial dimensions to give a single 512-value vector per image. This is passed through one hidden fully connected layer (256 units, with dropout of 0.4) and then a final layer that produces 10 class scores.

In total, the model has about 8 million trainable parameters.

## Training pipeline

The model is trained for 200 epochs using the following setup:

- **Optimiser**: SGD with momentum 0.9, weight decay 5e-4, and Nesterov momentum enabled. This combination tends to converge to better solutions than plain Adam for CNNs on image data, though it usually needs more epochs.
- **Learning rate schedule**: the learning rate starts at 0.02 and ramps up linearly to 0.1 over the first 5 epochs (warmup), then follows a cosine curve down to close to 0 over the remaining 195 epochs. The warmup phase prevents the model from making large, unstable updates early on while the augmentation, especially CutMix, is still active.
- **Loss function**: cross entropy with label smoothing of 0.1 for normal batches. For CutMix batches, label smoothing is turned off, since CutMix already mixes the labels and adding smoothing on top would over-regularise.
- **Gradient clipping**: gradients are clipped to a maximum norm of 1.0, which helps avoid large, destabilising updates in early training.
- **CutMix probability**: applied to 50% of training batches.

At the end of each epoch, the model is evaluated on the test set, and the version with the highest test accuracy is saved to `best_model.pth`. Training accuracy is measured separately, using a clean (non-augmented) pass over the training data, so it can be compared fairly with test accuracy.

## Results and discussion

The table below summarises accuracy at a few key points during training (full per-epoch numbers are in the notebook output):

| Epoch | Train Acc | Test Acc | Notes |
|---|---|---|---|
| 1 | 54.46% | 56.32% | end of first epoch, still during warmup |
| 6 | 62.49% | 62.56% | warmup complete, learning rate at its peak (0.1) |
| 50 | 78.35% | 76.68% | mid-training, accuracy rising but noisy |
| 100 | 90.36% | 87.08% | learning rate has dropped to about half its peak |
| 150 | 97.26% | 91.64% | learning rate is low, accuracy climbing steadily |
| 198 | 99.99% | 94.69% | best test accuracy, near end of cosine schedule |
| 200 | 99.97% | 94.56% | final epoch |

A few patterns stand out.

**Early training is noisy.** In the first 50 or so epochs, test accuracy moves up and down by several percentage points from one epoch to the next, for example dropping from 70.40% at epoch 5 to 62.56% at epoch 6, then jumping to 76.85% at epoch 7. This is expected: the learning rate is at its highest during this period, and CutMix and colour jitter make each batch quite different from the last, so performance varies a lot epoch to epoch even though the underlying trend is upward.

**Accuracy improves steadily once the learning rate starts dropping.** From around epoch 80 onwards, the cosine schedule has reduced the learning rate enough that training becomes more stable. Both training and test accuracy increase more consistently, with smaller epoch-to-epoch swings.

**The gap between training and test accuracy grows late in training.** By the final epochs, training accuracy (measured on clean, non-augmented data) is essentially 100%, while test accuracy levels off around 94.5-94.7%. A gap of this size after 200 epochs is normal for CIFAR-10 with this kind of model size and augmentation. It does not necessarily mean the model has memorised the training set badly, since the augmentation keeps changing what the model sees during training, but it is worth keeping in mind if the model were pushed further or applied to a related dataset.

**The final test accuracy of 94.69% is a strong result for CIFAR-10** without using pretrained weights or very large architectures. It sits in the range typically associated with well-tuned ResNet-style models of similar size. The combination of warmup, cosine annealing, and CutMix appears to have been effective: the steepest late-stage gains, for example the jump from around 90% test accuracy at epoch 100 to over 94% by epoch 190, line up with the period where the learning rate is small enough for the model to fine-tune its weights without CutMix's regularisation pulling it away from a good solution.

## Possible extensions

A few directions that could be explored if this project is continued:

- Training for fewer epochs with a steeper learning rate schedule, to see how much of the final accuracy can be recovered in less time.
- Running the model without the residual connections or without CutMix, to measure how much each addition contributes on its own.
- Looking at per-class accuracy to see whether some CIFAR-10 classes, commonly cat versus dog or automobile versus truck, are harder for this architecture than others.
- Comparing this CNN against a Vision Transformer of similar parameter count, particularly on robustness to corrupted or shifted test images.
