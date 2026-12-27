import sys
from pathlib import Path
import time 

# Resolve the parent directory (project root) and add it to Python's search path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))




from NeuralNetworkClassic.network import LayerDense, ActivationSoftmax_LossCategoricalCrossEntropy, Loss, LossCategoricalCrossEntropy, ActivationReLU
import numpy as np

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


mnist = fetch_openml('mnist_784', version=1, as_frame=False)
X, y = mnist.data, mnist.target


X_train = X[:60000].astype(np.float32) / 255.0
y_train = y[:60000].astype(int)

X_test = X[60000:].astype(np.float32) / 255.0
y_test = y[60000:].astype(int)

x_t, x_val, y_t, y_val = train_test_split(
    X_train,
    y_train,
    test_size=5000,
    random_state=42,
    stratify=y_train
)

if __name__ == "__main__":

    # Build network
    layer_1 = LayerDense(seed=10, n_inputs=784, n_neurons=128, initialization="he")
    layer_2 = LayerDense(seed=20, n_inputs=128, n_neurons=64, initialization="he")
    layer_3 = LayerDense(seed=30, n_inputs=64, n_neurons=10, initialization="xavier")

    activation_l1 = ActivationReLU()
    activation_l2 = ActivationReLU()
    activation_l3 = ActivationSoftmax_LossCategoricalCrossEntropy()

    learning_rate = 0.05
    batch_size = 60
    epochs = 76

    n_samples = len(x_t)
    start_time = time.perf_counter()

    for epoch in range(epochs):

        # Shuffle training data
        indices = np.random.permutation(n_samples)

        x_t_shuffled = x_t[indices]
        y_t_shuffled = y_t[indices]

        epoch_loss = 0.0
        batches = 0

        # Mini-batch training
        for start in range(0, n_samples, batch_size):

            x_batch = x_t_shuffled[start:start + batch_size]
            y_batch = y_t_shuffled[start:start + batch_size]

            # Forward propagation
            layer_1_out = layer_1.forward(x_batch)
            layer_1_out_act = activation_l1.forward(layer_1_out)

            layer_2_out = layer_2.forward(layer_1_out_act)
            layer_2_out_act = activation_l2.forward(layer_2_out)

            layer_3_out = layer_3.forward(layer_2_out_act)
            layer_3_loss = activation_l3.forward(layer_3_out, y_batch)

            epoch_loss += layer_3_loss
            batches += 1

            # Backpropagation
            d_layer_3_loss = activation_l3.backward(
                activation_l3.output, y_batch
            )

            d_layer_3_out = layer_3.backward(d_layer_3_loss)

            d_layer_2_out_act = activation_l2.backward(d_layer_3_out)
            d_layer_2_out = layer_2.backward(d_layer_2_out_act)

            d_layer_1_out_act = activation_l1.backward(d_layer_2_out)
            layer_1.backward(d_layer_1_out_act)

            # Update parameters
            for layer in [layer_1, layer_2, layer_3]:
                layer.weights -= learning_rate * layer.dweights
                layer.biases -= learning_rate * layer.dbiases

        # Average training loss
        epoch_loss /= batches

        # Validation
        if epoch % 5 == 0:

            val_l1 = activation_l1.forward(layer_1.forward(x_val))
            val_l2 = activation_l2.forward(layer_2.forward(val_l1))
            val_l3 = layer_3.forward(val_l2)

            val_loss = activation_l3.forward(val_l3, y_val)

            val_predictions = np.argmax(
                activation_l3.output,
                axis=1
)

            val_accuracy = np.mean(val_predictions == y_val) * 100

        print(
            f"Epoch {epoch:3d} | "
            f"Train Loss: {epoch_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.2f}%"
        )
    end_time = time.perf_counter()
    print(f"Training: {end_time - start_time:.2f} seconds")
    # Final evaluation on official MNIST test set
    test_l1 = activation_l1.forward(layer_1.forward(X_test))
    test_l2 = activation_l2.forward(layer_2.forward(test_l1))
    test_l3 = layer_3.forward(test_l2)

    # Calculate test loss and obtain probabilities
    test_loss = activation_l3.forward(test_l3, y_test)

    test_predictions = np.argmax(
        activation_l3.output,
        axis=1
    )

    test_accuracy = np.mean(test_predictions == y_test) * 100

    print(f"\nFinal Test Loss: {test_loss:.4f}")
    print(f"Final Test Accuracy: {test_accuracy:.2f}%")

    # Save model
    np.savez_compressed(
        "mnist_model.npz",

        layer1_weights=layer_1.weights,
        layer1_biases=layer_1.biases,

        layer2_weights=layer_2.weights,
        layer2_biases=layer_2.biases,

        layer3_weights=layer_3.weights,
        layer3_biases=layer_3.biases
    )

    print("Model saved successfully!")
