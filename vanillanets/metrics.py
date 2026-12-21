import numpy as np


from vanillanets._targets import prepare_targets


def _to_labels(predictions, y):
    """
    Convert raw model outputs and ground truth into 1D label arrays
    suitable for classification metrics.

    - predictions: (n, 1) -> threshold at 0.5 -> (n,)
                    (n, C) -> argmax over classes -> (n,)
    - y:           (n, 1) -> flatten -> (n,)        [binary, or sparse if C > 1]
                    (n, C) -> argmax over classes -> (n,) [one-hot / soft, multiclass]
                    (n,)   -> unchanged
    """
    predictions = np.asarray(predictions)
    if predictions.ndim != 2:
        raise ValueError(
            "predictions must have shape (n_samples, n_outputs), "
            f"got shape {predictions.shape}"
        )

    kind = "binary" if predictions.shape[1] == 1 else "categorical"
    predictions, y = prepare_targets(predictions, y, kind)

    if predictions.shape[1] == 1:
        pred_labels = (predictions > 0.5).astype(int).reshape(-1)
        true_labels = y.astype(int).reshape(-1)
    else:
        pred_labels = np.argmax(predictions, axis=1)
        true_labels = np.argmax(y, axis=1) if y.ndim == 2 else y.astype(int)

    return pred_labels, true_labels


def _classification_score(predictions, y, binary_fn, class_fn):
    """Compute a binary score or macro-averaged multiclass score."""
    pred_arr = np.asarray(predictions)
    pred_labels, y_labels = _to_labels(pred_arr, y)

    if pred_arr.shape[1] == 1:
        tp, denom = binary_fn(pred_labels, y_labels)
        return float(tp / denom) if denom > 0 else 0.0

    # Macro-average over the union of true and predicted labels.
    classes = np.unique(np.concatenate([pred_labels, y_labels]))
    scores = []
    for c in classes:
        tp, denom = class_fn(pred_labels, y_labels, c)
        scores.append(tp / denom if denom > 0 else 0.0)
    return float(np.mean(scores))


class Accuracy:
    """Fraction of correct predictions. Works for binary and multiclass."""

    returns_scalar = True

    def calculate(self, predictions, y):
        predictions, y = _to_labels(predictions, y)
        return np.mean(predictions == y)


class Precision:
    """
    Binary precision: TP / (TP + FP).
    For multiclass, computes macro-averaged precision (mean over classes).
    """

    returns_scalar = True

    def calculate(self, predictions, y):
        def _binary(p, t):
            tp = np.sum((p == 1) & (t == 1))
            fp = np.sum((p == 1) & (t == 0))
            return tp, tp + fp

        def _per_class(p, t, c):
            tp = np.sum((p == c) & (t == c))
            fp = np.sum((p == c) & (t != c))
            return tp, tp + fp

        return _classification_score(predictions, y, _binary, _per_class)


class Recall:
    """
    Binary recall: TP / (TP + FN).
    For multiclass, computes macro-averaged recall (mean over classes).
    """

    returns_scalar = True

    def calculate(self, predictions, y):
        def _binary(p, t):
            tp = np.sum((p == 1) & (t == 1))
            fn = np.sum((p == 0) & (t == 1))
            return tp, tp + fn

        def _per_class(p, t, c):
            tp = np.sum((p == c) & (t == c))
            fn = np.sum((p != c) & (t == c))
            return tp, tp + fn

        return _classification_score(predictions, y, _binary, _per_class)


class F1Score:
    """Harmonic mean of precision and recall."""

    returns_scalar = True

    def calculate(self, predictions, y):
        p = Precision().calculate(predictions, y)
        r = Recall().calculate(predictions, y)
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)


class ConfusionMatrix:
    """
    Returns an (n_classes, n_classes) integer matrix where
    rows = true labels, columns = predicted labels.

    num_classes can be passed explicitly (recommended), otherwise
    it is inferred from the data (max label + 1), which may miss
    classes absent from a given batch.
    """

    returns_scalar = False

    def calculate(self, predictions, y, num_classes=None):
        predictions, y = _to_labels(predictions, y)
        n = num_classes if num_classes is not None else int(max(predictions.max(), y.max())) + 1

        cm = np.zeros((n, n), dtype=int)
        for true_label, pred_label in zip(y, predictions):
            cm[true_label, pred_label] += 1
        return cm


class R2Score:
    """Coefficient of determination for regression. 1.0 is a perfect fit."""

    returns_scalar = True

    def calculate(self, y_pred, y_true):
        y_pred, y_true = prepare_targets(y_pred, y_true, "regression")
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        return 1 - ss_res / (ss_tot + 1e-7)


class MAE:
    """Mean Absolute Error for regression."""

    returns_scalar = True

    def calculate(self, y_pred, y_true):
        y_pred, y_true = prepare_targets(y_pred, y_true, "regression")
        return np.mean(np.abs(y_true - y_pred))


class RMSE:
    """Root Mean Squared Error for regression."""

    returns_scalar = True

    def calculate(self, y_pred, y_true):
        y_pred, y_true = prepare_targets(y_pred, y_true, "regression")
        return np.sqrt(np.mean((y_true - y_pred) ** 2))