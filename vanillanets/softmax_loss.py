import numpy as np
from vanillanets.activations import Softmax
from vanillanets.losses import CategoricalCrossEntropy
from vanillanets._targets import prepare_targets

class Activation_Softmax_Loss_CategoricalCrossentropy:
    """
    Combined Softmax activation and cross-entropy loss for faster backward step
    """
    def __init__(self):
        self.activation = Softmax()
        self.loss = CategoricalCrossEntropy()

    # Forward pass
    def forward(self, inputs, y_true):
        # Output layer's activation function
        self.activation.forward(inputs)
        # Set the output
        self.output = self.activation.output
        # Calculate and return loss value
        return self.loss.calculate(self.output, y_true)

    def backward(self, dvalues, y_true):
        """Gradient ``(predictions - targets) / n_samples``.

        Sparse labels are expanded to one-hot rows. Two-dimensional targets are
        subtracted as given. That matches the logit gradient of softmax plus
        categorical cross-entropy only when each target row sums to 1.
        """
        dvalues, y_true = prepare_targets(dvalues, y_true, "categorical")
        samples = dvalues.shape[0]

        if y_true.ndim == 1:
            one_hot = np.zeros_like(dvalues)
            one_hot[np.arange(samples), y_true] = 1
            y_true = one_hot

        self.dinputs = (dvalues - y_true) / samples