import numpy



numpy.random.seed(0)

X = [[1.0, -2.0, -3.0, 4.0],
    [2.0, -3.0, 4.0, -5.0],
    [-3.0, 4.0, 5.0, -6.0]]


class DenseLayer:
    
    def __init__(self, n_inputs, n_neurons):
        self.weights = numpy.random.randn(n_inputs, n_neurons)
        self.biases = numpy.zeros((1, n_neurons))
    def forward(self, inputs):
        self.output = numpy.dot(inputs, self.weights) + self.biases

class ActivationReLU:
    def forward(self, inputs):
        self.output = numpy.maximum(0, inputs)

class ActivationSoftmax:
    def forward(self, inputs):
        exp_values = numpy.exp(inputs - numpy.max(inputs, axis=1, keepdims=True))
        probabilities = exp_values/numpy.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities

l1 = DenseLayer(n_inputs=4, n_neurons=5)
act1 = ActivationReLU()

l2 = DenseLayer(n_inputs=5, n_neurons=5)
act2 = ActivationSoftmax()

l1.forward(X)
act1.forward(l1.output)

l2.forward(act1.output)
act2.forward(l2.output)


print(act2.output)
