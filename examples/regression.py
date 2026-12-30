"""Regression with live batch metrics and low-overhead health sampling."""

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from examples._options import example_monitor, training_options
from vanillanets import (
    Adam,
    DenseLayer,
    Linear,
    MAE,
    MeanSquaredError,
    Model,
    R2Score,
    ReLU,
    RMSE,
)


def main():
    args = training_options(__doc__, epochs=40, default="efficient")
    X, y = fetch_california_housing(return_X_y=True)
    y = y.reshape(-1, 1)
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X), 15_000, replace=False)
    X, y = X[indices], y[indices]
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)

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
        epochs=args.epochs,
        batch_size=128,
        shuffle=True,
        monitor=example_monitor(args),
        validation_data=(X_val, y_val),
    )
    if args.monitor == "off":
        loss, metrics = model.evaluate(X_val, y_val)
        print(f"Validation loss {loss:.5g}", metrics)


if __name__ == "__main__":
    main()
