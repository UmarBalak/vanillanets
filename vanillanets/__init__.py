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

try:
    __version__ = _package_version("vanillanets")
except PackageNotFoundError:
    __version__ = "0.0.0+dev"

__author__ = "Umar Balak"
__license__ = "MIT"

# Core model and layer
from .model import Model
from .layers import DenseLayer
from .callbacks import (
    Callback,
    Checkpoint,
    EarlyStopping,
    History,
    LearningRateScheduler,
    TrainingContext,
)
from .monitors import HealthCheck, LayerStats, TrainingRecorder
from .testing import check_gradients
from .views import (
    ConsoleMonitor,
    Dashboard,
    plot_decision_boundary,
    plot_history,
    plot_weights,
)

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
    MeanSquaredError,
)

# Optimizers
from .optimizers import SGD, Adam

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
    "EarlyStopping",
    "LearningRateScheduler",
    "Checkpoint",
    "TrainingRecorder",
    "LayerStats",
    "HealthCheck",
    "check_gradients",
    "ConsoleMonitor",
    "Dashboard",
    "plot_history",
    "plot_weights",
    "plot_decision_boundary",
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
    "MeanSquaredError",
    # Optimizers
    "SGD",
    "Adam",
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
