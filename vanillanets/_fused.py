import numpy as np

from vanillanets._targets import prepare_targets


class _FusedSoftmaxCrossEntropy:
    """Combined Softmax + CategoricalCrossEntropy backward step."""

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
