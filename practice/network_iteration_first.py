import numpy as np

from typing import Annotated

from data_manager import create_data as cd
from data_manager import visualize_data as vd


class LayerDense:
    def __init__(
        self,
        seed, 
        n_inputs: Annotated[int, "Number of inputs from the previous layer"], 
        n_neurons: Annotated[int, "Number of neurons in the current layer"], 
        dimension):   
        #sizerow must be collumns in input, size column is number of neurons
        
        self.rng = np.random.default_rng(seed)
        self.dimension = dimension
        self.n_inputs = n_inputs
        self.n_neurons = n_neurons
        self.weights = self.rng.uniform(-0.1, 0.1, (dimension, n_inputs, n_neurons))
        self.biases = self.rng.uniform(-0.1, 0.1, (dimension, 1, n_neurons))
    
    def forward(self, inputs):
        output = inputs @ self.weights + self.biases #no Transpose needed
        return output
    

class ActivationReLU:
    def forward(self, inputs):
        self.output = np.maximum(0, inputs)
        return self.output
    
    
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

X , y = cd(points= 50, classes=2, n_features=3, dimensions=3, seed=3)

layer1 = LayerDense(seed=1, n_inputs=3, n_neurons=6, dimension=3)

layer1_out = layer1.forward(X)

act= ActivationReLU()
l1 = act.forward(layer1_out)

layer2 = LayerDense(seed=1, n_inputs=6, n_neurons=2, dimension=3)

layer2_out = layer2.forward(l1)

sofite = ActivationSoftmax()
l2 = sofite.forward(layer2_out)

loss = LossCategoricalCrossEntropy()
loss = loss.calculate(l2, y)

print(l2, l1, l2.shape, loss)

vd(X, y)



# Assumed X shape: (3, batch_size, 3)
# -> 3 parallel network instances (dimension=3)
# -> batch_size images per network (rows — flexible, not fixed in __init__)
# -> 3 features/pixels per single image (columns — must match n_inputs=3)

# 1. Hidden Layer: Takes 3 features per image -> extracts 6 hidden patterns/features
#    weights shape: (3, 3, 6) | biases shape: (3, 1, 6)
#layer1 = LayerDense(seed=1, n_inputs=3, n_neurons=6, dimension=3)

#    Multiplies X @ weights + biases across all 3 parallel networks simultaneously
#    layer1_out shape: (3, batch_size, 6) -> 3 networks, batch_size images, 6 raw scores
#layer1_out = layer1.forward(X)

# 2. Non-Linear Activation (ReLU): Replaces negative scores with 0 so the network can learn curves/shapes
#act = ActivationReLU()

#    l1 shape: (3, batch_size, 6) -> same shape as layer1_out, now activated
#l1 = act.forward(layer1_out)

# 3. Output Layer: Takes the 6 activated features -> compresses into 2 final class scores (e.g., Cat vs. Dog)
#    n_inputs=6 MUST match layer1's n_neurons=6 | n_neurons=2 matches the 2 target classes
#    weights shape: (3, 6, 2) | biases shape: (3, 1, 2)
#layer2 = LayerDense(seed=1, n_inputs=6, n_neurons=2, dimension=3)

#    Produces raw unnormalized scores (logits) for each of the 2 classes per image
#    layer2_out shape: (3, batch_size, 2) -> ready for Softmax to convert into class probabilities
#layer2_out = layer2.forward(l1)

'''if __name__ == "__main__":
    
    from data_manager import create_data 

    X, y = create_data(points=100, classes=3, n_features=4, seed=42)

    # Build network
    layer1 = LayerDense(seed=1, n_inputs=4, n_neurons=16)
    act1 = ActivationReLU()
    layer2 = LayerDense(seed=2, n_inputs=16, n_neurons=3)
    loss_activation = ActivationSoftmax_LossCategoricalCrossEntropy()

    learning_rate = 0.06

    for epoch in range(50001):
        # Forward pass
        out1 = layer1.forward(X)
        l1 = act1.forward(out1)
        out2 = layer2.forward(l1)
        loss = loss_activation.forward(out2, y)

        # Accuracy check every 200 epochs
        if epoch % 200 == 0:
            preds = np.argmax(loss_activation.output, axis=-1)
            acc = np.mean(preds == y)
            print(f"Epoch {epoch:4d} | Loss: {loss:.4f} | Acc: {acc:.4f}")

        # Backward pass
        d_loss = loss_activation.backward(loss_activation.output, y)
        d_l2 = layer2.backward(d_loss)
        d_act1 = act1.backward(d_l2)
        layer1.backward(d_act1)

        # Gradient descent parameter update
        layer1.weights -= learning_rate * layer1.dweights
        layer1.biases  -= learning_rate * layer1.dbiases
        layer2.weights -= learning_rate * layer2.dweights
        layer2.biases  -= learning_rate * layer2.dbiases



'''