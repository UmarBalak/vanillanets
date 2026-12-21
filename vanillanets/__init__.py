"""
VanillaNets - A transparent, NumPy-only neural network library.

A from-scratch implementation of core neural network components using only Python and NumPy.
Every component is written explicitly with clarity prioritized over convenience.

Main Classes:
    - Model: Sequential model for building neural networks
    - DenseLayer: Fully connected layers
    - Activation functions: Linear, ReLU, LeakyReLU, Tanh, Sigmoid, Softmax
    - Loss functions: BinaryCrossEntropy, CategoricalCrossEntropy, MeanSquaredError
    - Optimizers: SGD, Adam
    - Metrics: Accuracy, Precision, Recall, F1Score, ConfusionMatrix, R2Score, MAE, RMSE

Example Usage:
    >>> from vanillanets import Model, DenseLayer, Adam
    >>> from vanillanets.activations import ReLU, Sigmoid
    >>> from vanillanets.losses import BinaryCrossEntropy
    >>> from vanillanets.metrics import Accuracy
    >>>
    >>> model = Model()
    >>> model.add(DenseLayer(30, 64))
    >>> model.add(ReLU())
    >>> model.add(DenseLayer(64, 1))
    >>> model.add(Sigmoid())
    >>>
    >>> model.set(
    ...     loss=BinaryCrossEntropy(),
    ...     optimizer=Adam(learning_rate=0.01),
    ...     metrics={'accuracy': Accuracy()}
    ... )
    >>>
    >>> model.fit(X_train, y_train, epochs=100, validation_data=(X_val, y_val))
    >>> predictions = model.predict(X_test)
"""

from importlib.metadata import PackageNotFoundError, version as _package_version
import warnings

try:
    __version__ = _package_version("vanillanets")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

__author__ = "Umar Balak"
__license__ = "MIT"

# Core model and layer
from .model import Model
from .layers import DenseLayer
from .callbacks import Callback, History, TrainingContext

# Activation functions
from .activations import (
    Linear,
    ReLU,
    LeakyReLU,
    Sigmoid,
    Tanh,
    Softmax,
)

# Loss functions
from .losses import (
    BinaryCrossEntropy,
    CategoricalCrossEntropy,
    SparseCategoricalCrossEntropy,
    MeanSquaredError,
)

# Optimizers
from .optimizers import SGD, Adam, Optimizer_SGD, Optimizer_Adam

# Metrics
from .metrics import (
    Accuracy,
    Precision,
    Recall,
    F1Score,
    ConfusionMatrix,
    R2Score,
    MAE,
    RMSE,
)

__all__ = [
    # Core
    "Model",
    "DenseLayer",
    "Callback",
    "History",
    "TrainingContext",
    # Activations
    "Linear",
    "ReLU",
    "LeakyReLU",
    "Sigmoid",
    "Tanh",
    "Softmax",
    # Losses
    "BinaryCrossEntropy",
    "CategoricalCrossEntropy",
    "SparseCategoricalCrossEntropy",
    "MeanSquaredError",
    # Optimizers
    "SGD",
    "Adam",
    "Optimizer_SGD",
    "Optimizer_Adam",
    # Metrics
    "Accuracy",
    "Precision",
    "Recall",
    "F1Score",
    "ConfusionMatrix",
    "R2Score",
    "MAE",
    "RMSE",
]


def __getattr__(name):
    if name == "Accuracy_Legacy":
        warnings.warn(
            "Accuracy_Legacy is deprecated and will be removed in v1.2.0; "
            "use vanillanets.Accuracy instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .accuracy import Accuracy as legacy_accuracy

        return legacy_accuracy
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
