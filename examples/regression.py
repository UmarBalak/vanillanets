"""Regression with live batch metrics and low-overhead health sampling."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from vanillanets import (
    Adam,
    DenseLayer,
    HealthCheck,
    Linear,
    LiveMonitor,
    MAE,
    MeanSquaredError,
    Model,
    R2Score,
    ReLU,
    RMSE,
)

X, y = fetch_california_housing(return_X_y=True)
y = y.reshape(-1, 1)
rng = np.random.default_rng(42)
indices = rng.choice(len(X), 15_000, replace=False)
X, y = X[indices], y[indices]
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Model(seed=42)
model.add(DenseLayer(8, 64, init="he", seed=1))
model.add(ReLU())
model.add(DenseLayer(64, 64, init="he", seed=2))
model.add(ReLU())
model.add(DenseLayer(64, 1, init="xavier", seed=3))
model.add(Linear())
model.set(
    loss=MeanSquaredError(),
    optimizer=Adam(learning_rate=0.01, decay=1e-3),
    metrics={"r2": R2Score(), "mae": MAE(), "rmse": RMSE()},
)

model.fit(
    X_train,
    y_train,
    epochs=40,
    batch_size=128,
    shuffle=True,
    print_every=0,
    validation_data=(X_test, y_test),
    callbacks=[
        LiveMonitor.from_config(),
        HealthCheck(every=100, action="record"),
    ],
)

test_loss, test_metrics = model.evaluate(X_test, y_test)
print(f"\nTest loss: {test_loss:.4f}")
for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")
