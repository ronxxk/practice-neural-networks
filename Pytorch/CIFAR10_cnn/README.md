# CIFAR-10 CNN Image Classifier

A convolutional neural network built with **PyTorch** to classify images
from the CIFAR-10 dataset into 10 categories. This repository contains
the model and its training/inference code. The browser-based CNN
visualizer is a separate project.

## Overview

The model takes an RGB image, resizes it to **32 × 32**, applies
normalization, and predicts one of the 10 CIFAR-10 classes.

**Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse,
ship, truck.

## Model architecture

The CNN uses two convolutional blocks followed by fully connected
layers:

  ------------------------------------------------------------------------
  Stage                 Operation                                   Output
  --------------------- --------------------- ----------------------------
  Input                 RGB image                            `3 × 32 × 32`

  Convolution block 1   Conv2D (`3 → 32`,                   `32 × 14 × 14`
                        kernel `5 × 5`) →     
                        BatchNorm → ReLU →    
                        MaxPool               

  Convolution block 2   Conv2D (`32 → 64`,                    `64 × 5 × 5`
                        kernel `5 × 5`) →     
                        BatchNorm → ReLU →    
                        MaxPool               

  Flatten               Flatten feature                             `1600`
                        tensor                

  Fully connected 1     Linear → ReLU →                              `128`
                        Dropout (`p=0.3`)     

  Fully connected 2     Linear → ReLU                                 `64`

  Fully connected 3     Linear → ReLU                                 `32`

  Output                Linear                                        `10`
  ------------------------------------------------------------------------

The final layer produces 10 class logits. Softmax is applied during
inference when class probabilities are required.

## Training configuration and results

  Parameter                               Value
  -------------------------------- ------------
  Learning rate                          `0.05`
  Batch size                              `128`
  Epochs                                   `75`
  Final training loss (epoch 75)       `0.4672`
  Test accuracy                      **84.91%**

The reported test accuracy is the result of the trained model evaluated
on the CIFAR-10 test set.

## Dataset and preprocessing

The model is designed for **CIFAR-10**, which contains 60,000 colour
images across 10 classes.

The inference preprocessing used by the project is:

``` python
transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])
```

This converts image pixels to tensors and normalizes each RGB channel.
Use the same preprocessing at inference time as was used for the model.

## Requirements

-   Python 3.10 or later
-   PyTorch
-   torchvision
-   Pillow
-   matplotlib (if running the plotting/evaluation code)

Install the core dependencies:

``` bash
pip install torch torchvision pillow matplotlib
```

For CUDA acceleration, install the PyTorch build that matches your CUDA
environment using the instructions on the official PyTorch website.

## Training

The model is implemented in PyTorch. The training script loads CIFAR-10,
prepares the data, trains the CNN, and saves the learned parameters as a
PyTorch state dictionary.

Run the training script from the project directory (adjust the filename
if your training script has a different name):

``` bash
python train.py
```

The trained checkpoint used by the inference code is:

``` text
trained_net.pth
```

A state-dictionary checkpoint stores the learned weights and buffers,
not the Python model class itself. The same `CNN` architecture must
therefore be defined when loading it.

## Loading the trained model

Example inference setup:

``` python
import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

net = CNN().to(device)
state_dict = torch.load(
    "trained_net.pth",
    map_location=device,
    weights_only=True
)
net.load_state_dict(state_dict)
net.eval()
```

Use `net.eval()` for inference. This puts BatchNorm into evaluation mode
and disables Dropout.

For a single image, the model returns logits:

``` python
with torch.no_grad():
    logits = net(image_tensor)
    probabilities = torch.softmax(logits, dim=1)
    confidence, predicted_class = probabilities.max(dim=1)
```

## Checkpoint compatibility

The checkpoint must match the architecture defined in code. In
particular, this model uses:

-   `con1`: 3 input channels and 32 output channels, kernel size 5
-   `bn1`: 32 BatchNorm features
-   `con2`: 32 input channels and 64 output channels, kernel size 5
-   `bn2`: 64 BatchNorm features
-   `fc1`: 1600 input features and 128 output features
-   `fc2`: 128 → 64
-   `fc3`: 64 → 32
-   `fc4`: 32 → 10

If `load_state_dict` reports missing keys, unexpected keys, or
incompatible tensor shapes, check that the `CNN` class matches the one
used to create the checkpoint.

## Project structure

A typical project layout may look like:

``` text
CIFAR10_cnn/
├── train.py             # Model training
├── eval.py              # Model definition and inference/evaluation (if used)
├── trained_net.pth      # Saved model state dictionary
└── README.md
```

Your actual filenames may differ. Keep the checkpoint out of Git if it
is too large for your repository or if you prefer to distribute it
separately; document how to obtain it if you do so.

## Related project

The browser-based **CIFAR-10 CNN Vision Lab** is a separate frontend
project. It exports/uses the trained model parameters to perform
inference and visualize convolutional feature maps and fully connected
activations in the browser. This README focuses on the PyTorch CNN
itself, not the web demo.
