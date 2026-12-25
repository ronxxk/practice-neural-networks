import sys
from pathlib import Path

# Resolve the parent directory (project root) and add it to Python's search path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))




from NeuralNetworkClassic.network import LayerDense, ActivationSoftmax_LossCategoricalCrossEntropy,  ActivationReLU
import numpy as np
from DigitClassifier.training_rig import X_test, y_test

inputimg = input("Enter Index to verify (press Enter for full dataset): ")

if inputimg.strip():
    inputimg = int(inputimg)

    sample = X_test[inputimg].reshape(1, 784)
    label = y_test[inputimg]
else:
    sample = X_test
    label = y_test

model = np.load("mnist_model.npz")

layer_1 = LayerDense(seed=10, n_inputs=784, n_neurons= 128)
layer_2 = LayerDense (seed=10, n_inputs=128, n_neurons= 64)
layer_3 = LayerDense(seed=10, n_inputs=64, n_neurons=10)

activation_l1 = ActivationReLU()
activation_l2 = ActivationReLU()
activation_l3 = ActivationSoftmax_LossCategoricalCrossEntropy()


layer_1.weights = model["layer1_weights"]
layer_1.biases = model["layer1_biases"]

layer_2.weights = model["layer2_weights"]
layer_2.biases = model["layer2_biases"]

layer_3.weights = model["layer3_weights"]
layer_3.biases = model["layer3_biases"]

layer_1_out = layer_1.forward(sample)
layer_1_out_act = activation_l1.forward(layer_1_out)

layer_2_out = layer_2.forward(layer_1_out_act)
layer_2_out_act = activation_l2.forward(layer_2_out)

layer_3_out = layer_3.forward(layer_2_out_act)
predictions = activation_l3.activation.forward(layer_3_out)


predicted = np.argmax(predictions, axis=1)
if len(predicted) == 1:
    print("Actual:", label[0] if isinstance(label, np.ndarray) else label)
    print("Predicted:", predicted[0])
else:
    accuracy = np.mean(predicted == label)
    print(f"Accuracy: {accuracy * 100:.2f}%")