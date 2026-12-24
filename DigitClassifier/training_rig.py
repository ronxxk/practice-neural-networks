import sys
from pathlib import Path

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


x_t, x, y_t, y = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


x_t = x_t / 255.0
x = x / 255.0

y_t = y_t.astype(int)
y = y.astype(int)
if __name__ == "__main__":
    layer_1 = LayerDense(seed=10, n_inputs=784, n_neurons= 128)
    layer_2 = LayerDense (seed=10, n_inputs=128, n_neurons= 64)
    layer_3 = LayerDense(seed=10, n_inputs=64, n_neurons=10)

    activation_l1 = ActivationReLU()
    activation_l2 = ActivationReLU()
    activation_l3 = ActivationSoftmax_LossCategoricalCrossEntropy()

    learning_rate = 0.05

    batch_size = 60
    n_samples = len(x_t)


    for epoch in range(76):
        
        indices = np.random.permutation(n_samples)
        x_t_shuffled = x_t[indices]
        y_t_shuffled = y_t[indices]
        
        
        for start in range(0, n_samples, batch_size):
            
            x_batch = x_t_shuffled[start : start + batch_size]
            y_batch = y_t_shuffled[start : start + batch_size]

            layer_1_out = layer_1.forward(x_batch)
            layer_1_out_act = activation_l1.forward(layer_1_out)
            
            layer_2_out = layer_2.forward(layer_1_out_act)
            layer_2_out_act = activation_l2.forward(layer_2_out)
            
            layer_3_out = layer_3.forward(layer_2_out_act)
            layer_3_loss = activation_l3.forward(layer_3_out, y_batch )
            
            d_layer_3_loss = activation_l3.backward(activation_l3.output, y_batch )
            d_layer_3_out = layer_3.backward(d_layer_3_loss)
            d_layer_2_out_act = activation_l2.backward(d_layer_3_out)
            d_layer_2_out = layer_2.backward(d_layer_2_out_act)
            d_layer_1_out_act = activation_l1.backward(d_layer_2_out)
            layer_1.backward(d_layer_1_out_act)
            
            layer_1.weights -= learning_rate * layer_1.dweights
            layer_1.biases -= learning_rate * layer_1.dbiases

            layer_2.weights -= learning_rate * layer_2.dweights
            layer_2.biases -= learning_rate * layer_2.dbiases

            layer_3.weights -= learning_rate * layer_3.dweights
            layer_3.biases -= learning_rate * layer_3.dbiases

        if epoch % 5 == 0:
            print(f"Epoch {epoch:4d} | Loss: {layer_3_loss:.4f} | Learning Rate: {learning_rate}")
            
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