import numpy

inputs = [[1.0, 2.0, 3.0, 4.0],
          [2.0, 3.0, 4.0, 5.0],
          [3.0, 4.0, 5.0, 6.0]]

weights = [[0.1, -0.5, 0.9, 0.2],
           [0.4, -0.2, 0.2, 0.6],
           [0.2, -0.8, 0.8, 0.3]]

biases = [1, 2, 4]

l2_weights = [[0.1, -0.5, 0.9],
              [0.4, -0.2, 0.2],
              [0.2, -0.8, 0.8]]

l2_biases = [1, 2, 4]



output = numpy.dot(numpy.array(inputs) , numpy.array(weights).T) + biases
l2_output = numpy.dot(numpy.array(output) , numpy.array(l2_weights).T) + l2_biases


print(f"{output}\n {l2_output}")