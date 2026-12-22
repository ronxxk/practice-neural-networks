import numpy as np
from typing import Annotated

import numpy as np

from data_manager import create_data as cd
from data_manager import visualize_data as vd

def create_data(points, classes, n_features=2, dimensions=1, seed=None):
    rng = np.random.default_rng(seed)
    
    # X shape: (dimensions, total_samples, n_features)
    # y shape: (dimensions, total_samples)
    X = np.zeros((dimensions, points * classes, n_features))
    y = np.zeros((dimensions, points * classes), dtype='uint8')
    
    for d in range(dimensions):
        for class_number in range(classes):
            ix = range(points * class_number, points * (class_number + 1))
            r = np.linspace(0.0, 1.0, points)  # Radius
            
            # Generate generalized hyperspherical angles for n_features
            for f in range(n_features):
                # Base spiral twist + random noise
                t = np.linspace(class_number * 4, (class_number + 1) * 4, points) + rng.standard_normal(points) * 0.2
                
                # Alternate sin/cos across features to create N-D spiral curves
                if f % 2 == 0:
                    X[d, ix, f] = r * np.sin(t * 2.5 + f)
                else:
                    X[d, ix, f] = r * np.cos(t * 2.5 + f)
                    
            y[d, ix] = class_number
            
    return X, y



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
    
    
    


X , y = cd(points= 50, classes=2, n_features=3, dimensions=3, seed=3)

layer1 = LayerDense(seed=1, n_inputs=3, n_neurons=6, dimension=3)

layer1_out = layer1.forward(X)

act= ActivationReLU()
l1 = act.forward(layer1_out)

layer2 = LayerDense(seed=1, n_inputs=6, n_neurons=2, dimension=3)

layer2_out = layer2.forward(l1)

print(layer2_out, l1)

vd(X, y)