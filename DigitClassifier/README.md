# DigitClassifier 🧠

### A Neural Network Built from Scratch Using Python & NumPy

DigitClassifier is a handwritten digit recognition project featuring a fully connected neural network implemented from scratch using NumPy.

Rather than relying on high-level deep learning frameworks, the project implements the fundamental mechanics of neural networks, including forward propagation, backpropagation, activation functions, loss calculation, weight initialization and gradient descent.

It is trained on the MNIST dataset and achieves **97.84% test accuracy**.

The project also includes an interactive browser-based application where users can draw handwritten digits, run predictions using the trained model and explore its internal neural activity.

### 🚀 Live Demo

[**Try DigitClassifier – Interactive Digit Lab**](https://ronxxk.github.io/practice-neural-networks/)

---

## ✨ Features

- Neural network implemented from scratch using NumPy.
- Custom Dense layers and activation functions.
- Manual implementation of forward and backward propagation.
- ReLU and Softmax activation functions.
- Categorical Cross-Entropy loss.
- Mini-batch gradient descent.
- He and Xavier weight initialization.
- Model saving and loading using NumPy `.npz` files.
- Individual image and full-dataset evaluation.
- Interactive browser-based digit drawing and prediction.
- Visualisation of hidden-layer activations and weighted connections.

---

## 🧠 Neural Network Architecture

The classifier uses a fully connected Multi-Layer Perceptron (MLP).

```text
       INPUT                          

      784 pixels
          │
          ▼
     ┌─────────┐
     │  Dense  │
     │ 128     │  HIDDEN 1
     │  ReLU   │
     └─────────┘
          │
          ▼
     ┌─────────┐
     │  Dense  │
     │ 64      │  HIDDEN 2 
     │  ReLU   │
     └─────────┘
          │
          ▼
     ┌─────────┐
     │  Dense  │
     │ 10      │  OUTPUT
     │ Softmax │
     └─────────┘
          │
          ▼
     Digit: 0–9
```

### Architecture Details

| Layer          | Neurons | Activation |
| -------------- | ------: | ---------- |
| Input          |     784 | None       |
| Hidden Layer 1 |     128 | ReLU       |
| Hidden Layer 2 |      64 | ReLU       |
| Output Layer   |      10 | Softmax    |

Each input image is a 28 × 28 grayscale image flattened into a vector of 784 features.

### Trainable Parameters

| Layer     |     Weights |  Biases |       Total |
| --------- | ----------: | ------: | ----------: |
| Dense 1   |     100,352 |     128 |     100,480 |
| Dense 2   |       8,192 |      64 |       8,256 |
| Dense 3   |         640 |      10 |         650 |
| **Total** | **109,184** | **202** | **109,386** |

---

## 📊 Dataset

The project uses the MNIST handwritten digit dataset, retrieved using Scikit-learn's `fetch_openml()`.

| Property         |   Value |
| ---------------- | ------: |
| Total images     |  70,000 |
| Image dimensions | 28 × 28 |
| Input features   |     784 |
| Classes          |      10 |
| Training samples |  56,000 |
| Test samples     |  14,000 |

### Preprocessing

- Pixel values normalized from `[0, 255]` to `[0, 1]`.
- 80/20 training and testing split.
- Stratified sampling to preserve class distribution.
- Fixed random state for reproducibility.

---

## ⚙️ Training Configuration

The network uses mini-batch gradient descent.

| Hyperparameter    |                     Value |
| ----------------- | ------------------------: |
| Epochs            |                        75 |
| Batch Size        |                        60 |
| Learning Rate     |                      0.05 |
| Loss Function     | Categorical Cross-Entropy |
| Optimisation      |          Gradient Descent |
| Hidden Activation |                      ReLU |
| Output Activation |                   Softmax |

### Training Pipeline

1. Shuffle training samples.
2. Divide the dataset into mini-batches.
3. Perform forward propagation.
4. Calculate categorical cross-entropy loss.
5. Perform backpropagation.
6. Calculate gradients for weights and biases.
7. Update parameters using gradient descent.
8. Repeat for subsequent epochs.

The Softmax and Categorical Cross-Entropy combination uses the simplified output gradient:

[
\frac{\partial L}{\partial z} = \frac{p-y}{N}
]

where N is the batch size.

---

## 🧪 Experiments: Weight Initialization

One of the experiments investigated how different weight initialization strategies affect training and generalisation.

Two configurations were compared.

**Experiment 1 – Uniform Initialization**

Weights initialized using:

```python
self.weights = self.rng.uniform(
    -0.1, 0.1,
    (n_inputs, n_neurons)
)
```

**Experiment 2 – He + Xavier Initialization**

- He initialization for ReLU hidden layers.
- Xavier (Glorot) initialization for the output layer.

### Results

| Metric              | Uniform Initialization | He + Xavier |
| ------------------- | ---------------------: | ----------: |
| Validation Accuracy |                 97.68% |      97.86% |
| Validation Loss     |                 0.1119 |  **0.1040** |
| Test Accuracy       |                 97.84% |      97.84% |
| Test Loss           |                 0.1032 |  **0.0987** |

### Observations

- He + Xavier produced lower validation and test losses.
- Validation accuracy increased slightly.
- Test accuracy remained unchanged.
- Lower test loss suggests an improvement in the predicted probability distributions, despite identical classification accuracy.

This experiment demonstrates how initialization strategies can influence neural network optimization and model performance.

*Results are from the recorded experiment; further runs with different random seeds would help establish the consistency of the observed differences.*

---

## 🌐 Interactive Digit Lab

The project includes a browser-based interface for testing the trained neural network without requiring a Python backend.

[**Open Digit Lab**](https://ronxxk.github.io/practice-neural-networks/)

### Features

- Draw handwritten digits directly on a canvas.
- Convert drawings into 28 × 28 grayscale images.
- Load trained model parameters from `mnist_model.npz`.
- Perform inference directly in JavaScript.
- Display predicted digits and Softmax probabilities.
- Visualise selected hidden-layer activations.
- Visualise weighted contributions between neurons.
- Maintain a history of previous sketches.

### Neural Activity Visualisation

The visualisation uses actual intermediate activation values and trained weights from the loaded model.

It displays:

- The 14 strongest activations from Hidden Layer 1.
- The 12 strongest activations from Hidden Layer 2.
- All 10 output probabilities.
- Weighted contributions between displayed neurons.

The animation progressively reveals the results of the forward pass. It is a visual representation of the computation, not a literal simulation of neurons firing over time.

---

## 🖥️ Technologies Used

| Technology   | Purpose                                          |
| ------------ | ------------------------------------------------ |
| Python       | Neural network implementation                    |
| NumPy        | Matrix operations and neural network mathematics |
| Scikit-learn | MNIST dataset retrieval and splitting            |
| Matplotlib   | Data visualisation                               |
| JavaScript   | Browser-based inference                          |
| HTML / CSS   | Interactive interface                            |

---

## 📁 Project Structure

```text
DigitClassifier/
│
├── index.html          # Interactive Digit Lab
├── mnist_model.npz     # Saved trained model parameters
├── training_rig.py     # Dataset loading and model training
├── test_rig.py         # Model evaluation and inference
├── README.md
│
└── __pycache__/        # Python-generated cache files
```

The neural network layer implementations are maintained separately in the `NeuralNetworkClassic` module.

---

## 🚀 Running Locally

### 1. Clone the repository

```bash
git clone https://github.com/ronxxk/practice-neural-networks.git
cd practice-neural-networks/DigitClassifier
```

### 2. Install dependencies

```bash
pip install numpy scikit-learn matplotlib
```

Ensure the `NeuralNetworkClassic` module is also available on your Python import path.

### 3. Train the model

```bash
python training_rig.py
```

The script retrieves MNIST, preprocesses the dataset, trains the network and saves the trained parameters as:

```text
mnist_model.npz
```

### 4. Evaluate the model

```bash
python test_rig.py
```

The evaluation script loads the saved parameters and evaluates predictions against the test dataset.

### 5. Run the interactive application

Open `index.html` in your browser and load `mnist_model.npz` using the model upload button.

---

## 🎯 Learning Objectives

This project was developed to understand the internal mechanics of neural networks rather than relying entirely on high-level deep learning frameworks.

Concepts explored:

- Matrix multiplication and tensor shapes.
- Weights, biases and trainable parameters.
- Forward propagation.
- Activation functions and non-linearity.
- Softmax and probability distributions.
- Categorical Cross-Entropy.
- Chain rule and backpropagation.
- Gradient calculation.
- Gradient descent and mini-batch training.
- He and Xavier initialization.
- Model evaluation and generalisation.
- Saving, loading and deploying trained model parameters.

---

## 🔮 Future Improvements

- Confusion matrix and per-class accuracy.
- Visualisation of misclassified samples.
- Training and validation loss graphs.
- Comparison of different optimisers.
- Learning-rate scheduling experiments.
- Comparison with a PyTorch implementation.
- Further investigation of model confidence and generalisation.

---

## 👨‍💻 Author

Developed as a hands-on deep learning project to understand neural networks from their mathematical foundations to practical inference.

**Built with Python, NumPy and curiosity.**
