"""Watch a neural network learn from the public handwritten digits dataset."""

from examples._options import example_monitor, training_options

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from vanillanets.monitoring import print_classification_report
from vanillanets import (
    Accuracy,
    Adam,
    CategoricalCrossEntropy,
    DenseLayer,
    Model,
    ReLU,
    Softmax,
)


def main():
    args = training_options(__doc__, epochs=12, default="interactive", details=True)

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
        monitor=example_monitor(args, test_data=(X_test, y_test), image_shape=(8, 8)),
    )
    if args.monitor == "off":
        loss, metrics = model.evaluate(X_test, y_test)
        print(f"Held-out test  Loss {loss:.5g}  Accuracy {metrics['accuracy']:.2%}")

    if args.details:
        print_classification_report(history, model.predict(X_test), y_test, num_classes=10)


if __name__ == "__main__":
    main()
