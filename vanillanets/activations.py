import numpy as np

class Linear:

    def forward(self, inputs):
        self.inputs = inputs
        self.output = inputs

    def backward(self, grad_output):
        # The derivative is 1, so 1 * grad_output = grad_output
        self.dinputs = grad_output.copy()

class Sigmoid:

    def forward(self, inputs):
        self.inputs = inputs
        # Keep the exponent non-positive in both branches to prevent overflow.
        pos = inputs >= 0
        exp_neg = np.exp(np.where(pos, -inputs, inputs))
        self.output = np.where(pos, 1 / (1 + exp_neg), exp_neg / (1 + exp_neg))
        
    def backward(self, grad_output):
        # Derivative of Sigmoid is: output * (1 - output)
        self.dinputs = grad_output * (1 - self.output) * self.output
        
class ReLU:

    def forward(self, inputs):
        # Remember inputs for backward pass
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, grad_output):
        # Since we need to modify the original variable, we make a copy first
        self.dinputs = grad_output.copy()
        
        # Zero gradient where input values were negative
        self.dinputs[self.inputs <= 0] = 0


class LeakyReLU:

    def forward(self, inputs):
        # Remember inputs for backward pass
        self.inputs = inputs
        self.output = np.where(inputs > 0, inputs, 0.1 * inputs)

    def backward(self, grad_output):
        # Make a copy of values first
        self.dinputs = grad_output.copy()
        
        # Multiply gradient by 0.1 where input values were negative or zero
        self.dinputs[self.inputs <= 0] *= 0.1

class Tanh:
    """
    NumPy provides direct, built-in function for Tanh 
    because it is a standard mathematical function (hyperbolic tangent), 
    just like sine or cosine.
    """

    def forward(self, inputs):
        """
        # self.output = (np.exp(inputs) - np.exp(-inputs)) / (np.exp(inputs) + np.exp(-inputs))

        # Manual formula for tanh works mathematically for small/typical inputs 
        # but produces nan for large values because np.exp(inputs) overflows (is too large for float storage), 
        # and the denominator also overflows, leading to division by infinity or undefined math.
        """
        
        # The objective is to utilize NumPy for implementing the neural network, rather than hardcoding operations using pure Python.
        self.inputs = inputs
        self.output = np.tanh(inputs)

    def backward(self, grad_output):
            # Derivative of Tanh is: 1 - (output)^2
            self.dinputs = grad_output * (1 - self.output ** 2)

class Softmax:

    def forward(self, inputs):
        self.inputs = inputs
        # Get unnormalized probabilities
        exp_values = np.exp(inputs - np.max(inputs, axis=1, keepdims=True))
        # Normalize them for each sample
        probabilities = exp_values / np.sum(exp_values, axis=1, keepdims=True)
        self.output = probabilities

    def backward(self, grad_output):
        dot = np.sum(grad_output * self.output, axis=1, keepdims=True)
        self.dinputs = self.output * (grad_output - dot)
