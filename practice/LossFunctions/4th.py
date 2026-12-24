import numpy



numpy.random.seed(0)

X = [[1.0, -2.0, -3.0, 4.0],
    [2.0, -3.0, 4.0, -5.0],
    [-3.0, 4.0, 5.0, -6.0]]

y = numpy.array([0, 1, 2])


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

class Loss:
    def calculate(self, output, y):
        sample_loss = self.forward(output, y)
        data_loss = numpy.mean(sample_loss)
        return data_loss

class Loss_CategoricalCrossentropy(Loss):
    def forward(self, y_pred, y_true):
        samples = len(y_pred) 
        y_pred_clipped = numpy.clip(y_pred, 1e-7, 1-1e-7) 
        if len(y_true.shape) == 1:
            correct_confidences = y_pred_clipped[range(samples), y_true]
            
        elif len(y_true.shape) == 2:
            correct_confidences = numpy.sum(y_pred_clipped * y_true, axis=1)
            
        negative_log_likelihoods = -numpy.log(correct_confidences)
        
        return negative_log_likelihoods


l1 = DenseLayer(n_inputs=4, n_neurons=5)
act1 = ActivationReLU()

l2 = DenseLayer(n_inputs=5, n_neurons=5)
act2 = ActivationSoftmax()

l1.forward(X)
act1.forward(l1.output)

l2.forward(act1.output)
act2.forward(l2.output)


print(act2.output)

loss_function = Loss_CategoricalCrossentropy()
loss = loss_function.calculate(act2.output, y)

predictions = numpy.argmax(act2.output, axis=1)

if len(y.shape) == 2:          # handle one-hot labels too
    y_classes = numpy.argmax(y, axis=1)
else:
    y_classes = y

accuracy = numpy.mean(predictions == y_classes)

print("loss:", loss)
print("accuracy:", accuracy)