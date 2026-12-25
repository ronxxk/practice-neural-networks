import numpy as np

from typing import Annotated


class LayerDense:
    def __init__(
        self,
        seed, 
        n_inputs: Annotated[int, "Number of inputs from the previous layer"], 
        n_neurons: Annotated[int, "Number of neurons in the current layer"], 
        initialization: Annotated[str, "he for HE Initialization. Else xavier for Sigmoid/TanH (Xavier is default)"] = "xavier"
        ):   
        #sizerow must be collumns in input, size column is number of neurons
        
        self.rng = np.random.default_rng(seed)        
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        if initialization == "he":
            limit = np.sqrt(6 / n_inputs)

        elif initialization == "xavier":
            limit = np.sqrt(6 / (n_inputs + n_neurons))

        else:
            raise ValueError("Unknown initialization method")

        self.weights = self.rng.uniform(
            -limit, limit,
            (n_inputs, n_neurons)
        )

        self.biases = np.zeros((1, n_neurons))
        
    def forward(self, inputs):
        self.inputs = inputs  # Stored for backward pass
        self.output = inputs @ self.weights + self.biases  # No transpose needed
        return self.output
    
    def backward(self, dvalues):
        
        # Partial derivative w.r.t. weights: (dimension, n_inputs, batch) @ (dimension, batch, n_neurons)
        self.dweights = np.swapaxes(self.inputs, -1, -2) @ dvalues
        
        # Partial derivative w.r.t. biases: sum across batch axis (axis=1)
        self.dbiases = np.sum(dvalues, axis=0, keepdims=True)
        
        # Partial derivative w.r.t. inputs: passed backward to the previous layer
        self.dinputs = dvalues @ np.swapaxes(self.weights, -1, -2)
        
        return self.dinputs

class ActivationReLU:
    
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)
        return self.output
    
    def backward(self, dvalues):
        self.dinputs = dvalues.copy()
        self.dinputs[self.inputs <= 0] = 0
        return self.dinputs

    
class ActivationSoftmax:
    
    def forward(self, inputs):
        exp_values = np.exp(inputs - np.max(inputs, axis=-1, keepdims=True))
        probabilities = exp_values / np.sum(exp_values, axis=-1, keepdims=True)
        self.output = probabilities
        return self.output
    
class Loss: #returns avg loss form loss function
    
    def calculate(self, output, y):
        sample_loss = self.forward(output, y)
        data_loss = np.mean(sample_loss)
        return data_loss

class LossCategoricalCrossEntropy(Loss):
    
    def forward(self, y_pred, y_true):
        # Clip data to prevent division by 0
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        # Sparse labels: y_true has 1 fewer dimension than y_pred
        # e.g., y_pred is (3, 4, 2) and y_true is (3, 4)
        if y_true.ndim == y_pred.ndim - 1:
            # np.take_along_axis selects along the last axis (-1) for any shape
            correct_confidences = np.take_along_axis(
                y_pred_clipped, 
                y_true[..., np.newaxis], 
                axis=-1
            ).squeeze(axis=-1)

        # One-hot encoded labels: y_true has the exact same shape as y_pred
        # e.g., both y_pred and y_true are (3, 4, 2)
        elif y_true.ndim == y_pred.ndim:
            correct_confidences = np.sum(y_pred_clipped * y_true, axis=-1)

        else:
            raise ValueError(f"Incompatible shapes: y_pred {y_pred.shape} and y_true {y_true.shape}")

        negative_log_likelihoods = -np.log(correct_confidences)
        return negative_log_likelihoods 

class ActivationSoftmax_LossCategoricalCrossEntropy:

    def __init__(self):
        self.activation = ActivationSoftmax()
        self.loss = LossCategoricalCrossEntropy()

    def forward(self, inputs, y_true):
        self.output = self.activation.forward(inputs)
        return self.loss.calculate(self.output, y_true)

    def backward(self, dvalues, y_true):
        # dvalues is self.output (Softmax probabilities) of shape (..., classes)
        samples = dvalues.shape[0]  # Batch size (rows)

        # If labels are one-hot encoded, convert them into discrete class indices
        if y_true.ndim == dvalues.ndim:
            y_true = np.argmax(y_true, axis=-1)

        self.dinputs = dvalues.copy()

        # Subtract 1 from the predicted probability at the true class index (works for any N-D shape)
        idx = np.indices(y_true.shape, sparse=True)
        self.dinputs[(*idx, y_true)] -= 1

        # Normalize gradient across the batch size
        self.dinputs = self.dinputs / samples
        return self.dinputs





if __name__ == "__main__":
    
    from data_manager import create_data 

    X, y = create_data(
        points=100,
        classes=3,
        n_features=4,
        seed=42
    )

    layer1 = LayerDense(seed=1, n_inputs=4, n_neurons=16)
    act1 = ActivationReLU()

    layer2 = LayerDense(seed=2, n_inputs=16, n_neurons=3)

    loss_activation = ActivationSoftmax_LossCategoricalCrossEntropy()

    learning_rate = 0.06

    for epoch in range(50001):

        # Forward
        out1 = layer1.forward(X)
        l1 = act1.forward(out1)

        out2 = layer2.forward(l1)
        loss = loss_activation.forward(out2, y)

        if epoch % 200 == 0:
            preds = np.argmax(loss_activation.output, axis=1)
            acc = np.mean(preds == y)

            print(f"Epoch {epoch} | Loss: {loss:.4f} | Acc: {acc:.4f}")

        # Backward
        d_loss = loss_activation.backward(loss_activation.output, y)

        d_l2 = layer2.backward(d_loss)
        d_act1 = act1.backward(d_l2)

        layer1.backward(d_act1)

        # Update
        for layer in [layer1, layer2]:
            layer.weights -= learning_rate * layer.dweights
            layer.biases -= learning_rate * layer.dbiases




