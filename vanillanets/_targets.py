"""Validate and align prediction and target arrays."""

import numpy as np


def prepare_targets(y_pred, y, kind):
    """Return ``(y_pred, y)`` with ``y`` shaped for ``kind``.

    ``kind`` is ``"categorical"``, ``"binary"``, or ``"regression"``.

    Categorical ``(n, 1)`` targets are squeezed to sparse labels ``(n,)`` only
    when the prediction has more than one column. A single-column categorical
    prediction keeps ``(n, 1)`` as a soft target. Other ``(n, C)`` categorical
    targets stay soft labels.

    Binary and regression targets expand ``(n,)`` to ``(n, 1)``, then must be
    2-D with the same number of columns as ``y_pred``.
    """
    if kind not in ("categorical", "binary", "regression"):
        raise ValueError(
            "kind must be 'categorical', 'binary', or 'regression', "
            f"got {kind!r}"
        )

    y_pred = np.asarray(y_pred)
    y = np.asarray(y)
    _require_real_numeric(y_pred, "y_pred")
    _require_real_numeric(y, "y")

    if y_pred.ndim != 2:
        raise ValueError(
            "y_pred must have shape (n_samples, n_outputs), "
            f"got shape {y_pred.shape}"
        )
    if y_pred.size == 0 or y.size == 0:
        raise ValueError("y_pred and y must be non-empty")
    if not np.all(np.isfinite(y_pred)):
        raise ValueError("y_pred must contain only finite values")
    if not np.all(np.isfinite(y)):
        raise ValueError("y must contain only finite values")
    if y.ndim not in (1, 2):
        raise ValueError(
            "y must be a 1-D or 2-D array, "
            f"got shape {y.shape}"
        )
    if y.shape[0] != y_pred.shape[0]:
        raise ValueError(
            "y and y_pred must have the same number of samples, "
            f"got {y.shape[0]} and {y_pred.shape[0]}"
        )

    n_samples, n_outputs = y_pred.shape

    if kind == "categorical":
        if y.ndim == 2 and y.shape[1] == 1 and n_outputs > 1:
            y = np.reshape(y, (n_samples,))
        if y.ndim == 1:
            if not _is_integral(y):
                raise ValueError(
                    "sparse categorical targets must be integral class labels"
                )
            if np.any(y < 0) or np.any(y >= n_outputs):
                raise ValueError(
                    "sparse categorical targets must be in "
                    f"[0, {n_outputs - 1}]"
                )
            labels = y.astype(np.int64, copy=False)
            return y_pred, labels
        if y.ndim != 2 or y.shape[1] != n_outputs:
            raise ValueError(
                "categorical targets must be sparse labels of shape (n,) "
                f"or soft labels of shape (n, {n_outputs}), got {y.shape}"
            )
        return y_pred, y

    if y.ndim == 1:
        y = np.reshape(y, (n_samples, 1))
    if y.ndim != 2 or y.shape[1] != n_outputs:
        raise ValueError(
            f"{kind} targets must have shape (n, {n_outputs}) "
            f"to match y_pred, got {y.shape}"
        )
    return y_pred, y


def _require_real_numeric(array, name):
    dtype = array.dtype
    if np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating):
        return
    raise ValueError(
        f"{name} must have an integer or floating dtype, got {dtype}"
    )


def _is_integral(array):
    if np.issubdtype(array.dtype, np.integer):
        return True
    return bool(np.all(array == np.round(array)))
