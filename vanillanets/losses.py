import numpy as np

from vanillanets._targets import prepare_targets


class Loss:
    """Mean loss between the model output and the ground truth."""

    def calculate(self, output, y):
        sample_losses = self.forward(output, y)
        return np.mean(sample_losses)


class BinaryCrossEntropy(Loss):

    def forward(self, y_pred, y_true):
        """Per-element binary cross-entropy, shape ``(n, k)`` like ``y_pred``."""
        y_pred, y_true = prepare_targets(y_pred, y_true, "binary")

        # Clip both sides so a 0 or 1 prediction cannot send the log to infinity.
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)
        return -(
            y_true * np.log(y_pred_clipped)
            + (1 - y_true) * np.log(1 - y_pred_clipped)
        )

    def backward(self, grad_output, y_true):
        grad_output, y_true = prepare_targets(grad_output, y_true, "binary")
        samples = grad_output.shape[0]
        outputs = grad_output.shape[1]

        clipped = np.clip(grad_output, 1e-7, 1 - 1e-7)
        self.dinputs = -(y_true / clipped - (1 - y_true) / (1 - clipped)) / outputs
        self.dinputs = self.dinputs / samples

    def explain(self, y_pred, y_true, i):
        """Explain binary cross-entropy loss for sample ``i``."""
        y_pred_arr, y_true_arr = prepare_targets(y_pred, y_true, "binary")
        p = np.clip(y_pred_arr[i], 1e-7, 1 - 1e-7)
        t = y_true_arr[i]
        per_elem = -(t * np.log(p) + (1 - t) * np.log(1 - p))
        sample_loss = float(np.mean(per_elem))
        target_prob = float(np.mean(t * p + (1 - t) * (1 - p)))
        return {
            "target_probability": target_prob,
            "loss": sample_loss,
            "formula": "-(y * log(p) + (1 - y) * log(1 - p))",
            "summary": (
                f"sample {i}: target_probability={target_prob:.6g}, "
                f"loss={sample_loss:.6g}"
            ),
        }


class CategoricalCrossEntropy(Loss):

    def forward(self, y_pred, y_true):
        """Sample losses of shape ``(n,)``.

        Sparse labels read the predicted probability of the true class.
        Soft labels of shape ``(n, C)`` use ``-sum(y * log(p))`` over classes,
        which is ``-log(p_true)`` when ``y`` is one-hot.
        """
        y_pred, y_true = prepare_targets(y_pred, y_true, "categorical")
        y_pred_clipped = np.clip(y_pred, 1e-7, 1 - 1e-7)

        if y_true.ndim == 1:
            correct_confidences = y_pred_clipped[np.arange(y_pred.shape[0]), y_true]
            return -np.log(correct_confidences)

        return -np.sum(y_true * np.log(y_pred_clipped), axis=1)

    def backward(self, grad_output, y_true):
        grad_output, y_true = prepare_targets(grad_output, y_true, "categorical")
        samples = grad_output.shape[0]

        if y_true.ndim == 1:
            y_true = np.eye(grad_output.shape[1])[y_true]

        clipped = np.clip(grad_output, 1e-7, 1 - 1e-7)
        self.dinputs = -y_true / clipped
        self.dinputs = self.dinputs / samples

    def explain(self, y_pred, y_true, i):
        """Explain categorical cross-entropy loss for sample ``i``."""
        y_pred_arr, y_true_arr = prepare_targets(y_pred, y_true, "categorical")
        p = np.clip(y_pred_arr[i], 1e-7, 1 - 1e-7)
        if y_true_arr.ndim == 1:
            cls = int(y_true_arr[i])
            target_prob = float(p[cls])
            sample_loss = float(-np.log(p[cls]))
            return {
                "target_probability": target_prob,
                "loss": sample_loss,
                "formula": "-log(p[y_true])",
                "summary": (
                    f"sample {i} (class {cls}): target_probability={target_prob:.6g}, "
                    f"loss={sample_loss:.6g}"
                ),
            }

        t = y_true_arr[i]
        sample_loss = float(-np.sum(t * np.log(p)))
        target_prob = float(np.sum(t * p))
        return {
            "target_probability": target_prob,
            "loss": sample_loss,
            "formula": "-sum(y * log(p))",
            "summary": (
                f"sample {i} (soft): target_probability={target_prob:.6g}, "
                f"loss={sample_loss:.6g}"
            ),
        }


class MeanSquaredError(Loss):

    def forward(self, y_pred, y_true):
        y_pred, y_true = prepare_targets(y_pred, y_true, "regression")
        return np.mean((y_true - y_pred) ** 2, axis=-1)

    def backward(self, grad_output, y_true):
        grad_output, y_true = prepare_targets(grad_output, y_true, "regression")
        samples = grad_output.shape[0]
        outputs = grad_output.shape[1]
        self.dinputs = -2 * (y_true - grad_output) / outputs
        self.dinputs = self.dinputs / samples

    def explain(self, y_pred, y_true, i):
        """Explain mean squared error loss for sample ``i``."""
        y_pred_arr, y_true_arr = prepare_targets(y_pred, y_true, "regression")
        sample_loss = float(np.mean((y_true_arr[i] - y_pred_arr[i]) ** 2))
        return {
            "target_probability": None,
            "loss": sample_loss,
            "formula": "mean((y_true - y_pred)^2)",
            "summary": f"sample {i}: mse={sample_loss:.6g}",
        }
