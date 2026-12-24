# DigitClassifier

A handwritten digit recognition neural network built from scratch using **Python and NumPy**.

DigitClassifier implements a fully connected neural network with manually implemented forward propagation, backpropagation, activation functions, loss calculation and gradient descent. It is trained on the MNIST handwritten digit dataset and achieves **97.86% test accuracy**.

The project also includes an interactive browser-based visualiser where users can draw digits and see the trained network make predictions.

---

## Features

- Neural network implemented from scratch using NumPy.
- MNIST handwritten digit classification (0–9).
- Custom Dense, ReLU and Softmax layers.
- Manually implemented backpropagation.
- Categorical Cross-Entropy loss.
- Mini-batch gradient descent.
- Model parameter saving and loading using `.npz`.
- Individual image and full-dataset evaluation.
- Interactive browser-based digit drawing and prediction.
- Visualisation of hidden-layer activations and weighted connections.

---

## Neural Network Architecture

The model uses a three-layer fully connected neural network.

```text
Input Layer       Hidden Layer 1       Hidden Layer 2       Output Layer

  784       →        128         →         64         →        10
 Pixels             ReLU                  ReLU               Softmax
```

### Architecture Details

| Layer | Neurons | Activation |
|---|---:|---|
| Input | 784 | None |
| Hidden 1 | 128 | ReLU |
| Hidden 2 | 64 | ReLU |
| Output | 10 | Softmax |

Each input image is a 28 × 28 grayscale image, flattened into a vector containing 784 pixel values.

### Trainable Parameters

| Layer | Weights | Biases | Total |
|---|---:|---:|---:|
| Dense 1 | 100,352 | 128 | 100,480 |
| Dense 2 | 8,192 | 64 | 8,256 |
| Dense 3 | 640 | 10 | 650 |
| **Total** | **109,184** | **202** | **109,386** |

---

## Dataset

The project uses the **MNIST handwritten digit dataset**, retrieved through Scikit-learn's `fetch_openml()`.

Dataset specifications:

| Property | Value |
|---|---:|
| Total images | 70,000 |
| Image dimensions | 28 × 28 |
| Input features | 784 |
| Classes | 10 |
| Pixel range | 0–255 |
| Training samples | 56,000 |
| Testing samples | 14,000 |

### Preprocessing

- Pixel values are normalized from `[0, 255]` to `[0, 1]`.
- Dataset is split into 80% training and 20% testing.
- Stratified splitting preserves class proportions.
- `random_state=42` ensures reproducibility.

---

## Training

The network is trained using mini-batch gradient descent.

| Hyperparameter | Value |
|---|---:|
| Epochs | 75 |
| Batch size | 60 |
| Learning rate | 0.05 |
| Loss function | Categorical Cross-Entropy |
| Optimizer | Gradient Descent |
| Hidden activation | ReLU |
| Output activation | Softmax |

### Training Process

1. Shuffle training sample indices.
2. Divide the dataset into mini-batches.
3. Perform forward propagation.
4. Calculate categorical cross-entropy loss.
5. Perform backpropagation.
6. Calculate weight and bias gradients.
7. Update network parameters using gradient descent.
8. Repeat for subsequent epochs.

The Softmax activation and Categorical Cross-Entropy loss are combined during backpropagation for an efficient output-layer gradient calculation.

---

## Results

The trained model achieved the following test performance:

| Metric | Result |
|---|---:|
| Test Accuracy | **97.86%** |
| Test Samples | 14,000 |
| Correct Predictions | Approximately 13,700 |
| Incorrect Predictions | Approximately 300 |
| Trainable Parameters | 109,386 |

The model was evaluated on a separate test set that was not used during training.

---

## Interactive Digit Lab

The project includes `digit_lab.html`, an interactive browser-based demonstration of the trained neural network.

Users can draw handwritten digits and run inference directly in the browser.

### Features

- Draw digits using an interactive canvas.
- Convert drawings into 28 × 28 grayscale images.
- Load trained model weights from `mnist_model.npz`.
- Perform inference directly in JavaScript.
- Display predicted digits and Softmax probabilities.
- Visualise selected hidden-layer activations.
- Visualise weighted contributions between network layers.
- Keep a history of previous sketches.

The browser performs inference locally without requiring a Python backend.

### Neural Activity Visualisation

The visualiser displays:

- The 14 strongest activations from the first hidden layer.
- The 12 strongest activations from the second hidden layer.
- All 10 output probabilities.
- Weighted contributions between displayed neurons.

The visualisation uses actual intermediate activations and weights from the loaded model. Its progressive animation represents the forward pass visually rather than simulating computation over time.

---

## Project Structure

```text
DigitClassifier/
│
├── digit_lab.html       # Interactive browser-based visualiser
├── mnist_model.npz      # Saved trained model parameters
│
├── training_rig.py      # Dataset loading and model training
├── test_rig.py          # Model loading and evaluation
│
└── README.md
```

The neural network layer implementations are maintained separately in the `NeuralNetworkClassic` module.

---

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/ronxxk/practice-neural-networks/tree/main/DigitClassifier
cd DigitClassifier
```

### 2. Install dependencies

```bash
pip install numpy scikit-learn matplotlib
```

Ensure that the separately maintained `NeuralNetworkClassic` module is also available on your Python import path.

### 3. Train the model

```bash
python training_rig.py
```

The training script retrieves MNIST, preprocesses the data, trains the network and saves the trained parameters to:

```text
mnist_model.npz
```

The dataset is downloaded automatically through OpenML if it isn't already cached.

### 4. Evaluate the model

```bash
python test_rig.py
```

The evaluation script loads the saved weights and calculates predictions on the test dataset.

### 5. Open Digit Lab

Open `digit_lab.html` in a modern web browser.

Use the model upload option to load:

```text
mnist_model.npz
```

Draw a digit and run the prediction.

---

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main implementation |
| NumPy | Neural network mathematics and numerical operations |
| Scikit-learn | Dataset retrieval and train/test splitting |
| Matplotlib | Dataset visualisation |
| JavaScript | Browser-based model inference |
| HTML / CSS | Interactive Digit Lab interface |

---

## Learning Objectives

This project was developed to understand the internal mechanics of neural networks rather than relying entirely on high-level deep learning frameworks.

Concepts explored include:

- Matrix multiplication in neural networks.
- Weights, biases and trainable parameters.
- Forward propagation.
- Activation functions and non-linearity.
- Softmax probability distributions.
- Categorical Cross-Entropy.
- Chain rule and backpropagation.
- Gradient calculation and parameter updates.
- Mini-batch gradient descent.
- Model persistence and inference.
- Generalisation and evaluation on unseen data.

---

## Future Improvements

Potential directions for further development:

- Confusion matrix and per-class accuracy analysis.
- Visualisation of misclassified samples.
- Training and validation loss graphs.
- Experimentation with different architectures.
- Learning-rate and weight-initialisation experiments.
- Model comparison against a PyTorch implementation.
- Improved inference and confidence analysis.

---

## Author

Built as a hands-on deep learning project to explore neural networks from their mathematical foundations to practical model inference.

**Implementation:** Python + NumPy  
**Dataset:** MNIST  
**Model:** Fully Connected Neural Network