# DigitClassifier — PyTorch

A fully connected neural network built using **PyTorch** to classify handwritten digits from the MNIST dataset. This project explores neural network training, GPU acceleration, batch-size optimisation, and comparisons with a neural network previously implemented from scratch using NumPy.

## Overview

This project implements a Multi-Layer Perceptron (MLP) capable of recognising handwritten digits from 0 to 9.

The model is trained on the MNIST dataset containing 60,000 training images and evaluated on 10,000 test images.

### Results

- Best recorded test accuracy: **97.69%** (batch size 60)
- Lowest recorded test loss: **0.0963** (batch size 2048)
- Fastest recorded training: **5.23 seconds** (batch size 2048, 75 epochs)
- Hardware acceleration: NVIDIA GTX 1650 4GB using CUDA 13.2

## Architecture

The network consists of three fully connected layers with ReLU activation functions between hidden layers.

```text
Input Layer
784 neurons (28 × 28 pixels)
       |
       v
Dense Layer 1
128 neurons
       |
      ReLU
       |
       v
Dense Layer 2
64 neurons
       |
      ReLU
       |
       v
Output Layer
10 neurons
       |
       v
Class Prediction
0 - 9
```

### Model Configuration

| Parameter | Value |
|---|---:|
| Input features | 784 |
| Hidden layer 1 | 128 neurons |
| Hidden layer 2 | 64 neurons |
| Output classes | 10 |
| Activation | ReLU |
| Loss function | CrossEntropyLoss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Epochs | 75 |
| Trainable parameters | 109,386 |

The network outputs raw logits. Softmax is handled internally by PyTorch's `CrossEntropyLoss` during loss calculation.

## Dataset and Preprocessing

Dataset: MNIST handwritten digits.

Loaded using `torchvision.datasets.MNIST`.

Preprocessing:
- Images converted to PyTorch tensors using `transforms.ToTensor()`.
- Pixel values normalised to the range [0, 1].
- Images flattened from `(1, 28, 28)` into 784 features before entering the network.
- Labels retained as integer class indices.

Dataset split:

| Dataset | Samples |
|---|---:|
| Training | 60,000 |
| Testing | 10,000 |

## Training and GPU Acceleration

The model was trained using an NVIDIA GTX 1650 with 4 GB VRAM.

PyTorch configuration:
- PyTorch 2.16.0+cu132
- CUDA 13.2
- GPU: NVIDIA GeForce GTX 1650

An important optimisation was moving the complete MNIST dataset to GPU memory before training.

Instead of repeatedly transferring individual batches from CPU memory to GPU memory, the dataset remains on the GPU throughout training.

This significantly reduced training time.

The implementation uses mini-batch gradient descent with batches selected directly from GPU-resident tensors.

## Batch Size Experiments

The same architecture, optimizer and learning rate were used across the PyTorch experiments.

All experiments ran for 75 epochs.

| Batch Size | Training Time | Test Accuracy | Test Loss |
|---:|---:|---:|---:|
| 60 | 171.72 s | 97.69% | 0.2279 |
| 1024 | 9.72 s | 97.48% | 0.1249 |
| 2048 | **5.23 s** | 97.63% | **0.0963** |

### Observations

1. Increasing batch size significantly reduced training time.
2. Batch size 2048 achieved the fastest recorded training time.
3. The lowest test loss was also achieved with batch size 2048.
4. Batch size 60 achieved the highest test accuracy among these PyTorch experiments.

Larger batches reduce the number of optimizer updates per epoch, changing the optimisation process and potentially affecting generalisation.

## Comparison With NumPy Implementation

Before implementing this version, a similar neural network was developed entirely from scratch using NumPy.

That implementation included custom:
- Dense layers
- ReLU activation
- Softmax activation
- Categorical cross-entropy loss
- Backpropagation
- Gradient descent
- Weight initialisation methods

The following table compares the recorded results.

| Metric | NumPy Uniform | NumPy He/Xavier | PyTorch (60) | PyTorch (1024) | PyTorch (2048) |
|---|---:|---:|---:|---:|---:|
| Epochs | 75 | 75 | 75 | 75 | 75 |
| Batch size | 60 | 60 | 60 | 1024 | 2048 |
| Optimizer | GD | GD | Adam | Adam | Adam |
| Learning rate | 0.05 | 0.05 | 0.001 | 0.001 | 0.001 |
| Test accuracy | 97.84% | **97.94%** | 97.69% | 97.48% | 97.63% |
| Test loss | 0.1032 | 0.0998 | 0.2279 | 0.1249 | **0.0963** |
| Training time | — | 102.89 s | 171.72 s | 9.72 s | **5.23 s** |

*Note: The NumPy and PyTorch implementations use different optimizers and initialisation configurations. These results are experimental comparisons, not a controlled benchmark between frameworks.*

## Technologies Used

- Python
- PyTorch
- Torchvision
- NumPy
- Matplotlib
- CUDA

## Project Structure

```text
DigitClassifier-PyTorch/
│
├── data/
│   └── MNIST dataset
│
├── training_rig.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/ronxxk/practice-neural-networks
cd DigitClassifier-PyTorch
```

### 2. Install dependencies

```bash
pip install torch torchvision matplotlib numpy
```

For GPU acceleration, install a CUDA-enabled PyTorch build compatible with your NVIDIA driver from the official PyTorch installation selector:

https://pytorch.org/get-started/locally/

### 3. Run the training script

```bash
python training_rig.py
```

The MNIST dataset will automatically download if it isn't already present.

## Learning Objectives

This project helped explore:

- Building neural networks using PyTorch's `nn.Module`.
- Understanding tensors and tensor operations.
- Using automatic differentiation through `loss.backward()`.
- Training models using optimizers such as Adam.
- Working with GPU acceleration and CUDA.
- Understanding mini-batch training and batch-size effects.
- Optimising data pipelines to reduce CPU-GPU transfer overhead.
- Comparing a custom NumPy neural network with a PyTorch implementation.

## Future Improvements

- Implement CNN-based MNIST classification.
- Experiment with different optimizers, including SGD and AdamW.
- Compare learning-rate schedulers.
- Experiment with dropout and batch normalisation.
- Investigate mixed-precision training.
- Perform controlled benchmarks between NumPy and PyTorch.

---

**Part of my journey learning neural networks and deep learning, from implementing the fundamentals with NumPy to using modern deep learning frameworks.**