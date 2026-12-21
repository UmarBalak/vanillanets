import numpy as np

from vanillanets._targets import prepare_targets


class _FusedSoftmaxCrossEntropy:
    """Combined Softmax + CategoricalCrossEntropy backward step."""

    def backward(self, grad_output, y_true):
        """Gradient ``(predictions - targets) / n_samples``.

        Sparse labels are expanded to one-hot rows. Two-dimensional targets are
        subtracted as given. That matches the logit gradient of softmax plus
        categorical cross-entropy only when each target row sums to 1.
        """
        grad_output, y_true = prepare_targets(grad_output, y_true, "categorical")
        samples = grad_output.shape[0]

        if y_true.ndim == 1:
            one_hot = np.zeros_like(grad_output)
            one_hot[np.arange(samples), y_true] = 1
            y_true = one_hot

        self.dinputs = (grad_output - y_true) / samples
