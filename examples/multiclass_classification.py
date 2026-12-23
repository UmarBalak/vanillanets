"""Watch a neural network learn from the public handwritten digits dataset."""

import argparse
import math

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from vanillanets.monitoring import print_classification_report
from vanillanets import (
    Accuracy,
    Adam,
    CategoricalCrossEntropy,
    DenseLayer,
    LiveMonitor,
    Model,
    ReLU,
    Softmax,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--delay", type=float, default=0, help="Optional seconds to wait after each update.")
    parser.add_argument("--details", action="store_true",
                        help="Print the first 12 batch readings and the test confusion matrix.")
    parser.add_argument("--inspect-step", type=int, action="append", default=[], metavar="N",
                        help="Inspect optimizer update N (one-based, repeatable).")
    args = parser.parse_args()
    if any(step < 1 for step in args.inspect_step):
        parser.error("--inspect-step must be positive")
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")
    if not math.isfinite(args.delay) or args.delay < 0:
        parser.error("--delay must be finite and nonnegative")

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_holdout, y_holdout, test_size=0.5, random_state=42, stratify=y_holdout,
    )

    model = Model(seed=42)
    model.add(DenseLayer(64, 64, init="he", seed=1))
    model.add(ReLU())
    model.add(DenseLayer(64, 10, init="xavier", seed=2))
    model.add(Softmax())
    model.set(
        loss=CategoricalCrossEntropy(),
        optimizer=Adam(learning_rate=0.004),
        metrics={"accuracy": Accuracy()},
    )

    print(f"Handwritten digits  {len(y_train)} train  {len(y_val)} validation  {len(y_test)} test")
    history = model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=16,
        shuffle=True,
        validation_data=(X_val, y_val),
        monitor=LiveMonitor(
            profile="interactive", source="none", env=False,
            test_data=(X_test, y_test), image_shape=(8, 8),
            inspect_steps=args.inspect_step, delay=args.delay,
        ),
    )

    if args.details:
        print_classification_report(history, model.predict(X_test), y_test, num_classes=10)


if __name__ == "__main__":
    main()
