import numpy

numpy.random.seed(0)

X = [[1.0, 2.0, 3.0, 4.0],
    [2.0, 3.0, 4.0, 5.0],
    [3.0, 4.0, 5.0, 6.0]]


class DenseLayer():
    
    def __init__(self, n_inputs, n_neurons):
        self.weights = numpy.random.randn(n_inputs, n_neurons)
        self.biases = numpy.zeros((1, n_neurons))
    def forward(self, inputs):
        self.output = numpy.dot(inputs, self.weights) + self.biases


l1 = DenseLayer(n_inputs=4, n_neurons=5)

l2 = DenseLayer(n_inputs=5, n_neurons=5)

l1.forward(X)

print(l1.output)

l2.forward(l1.output)

print(l2.output)