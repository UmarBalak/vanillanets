"""Binary classification with live, sampled training observability.

Install example dependencies with ``pip install scikit-learn`` and
``pip install "vanillanets[monitor]"``. The monitor falls back to a lightweight
terminal line when Rich is unavailable.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from examples._options import example_monitor, training_options
from vanillanets import (
    Adam,
    Accuracy,
    BinaryCrossEntropy,
    DenseLayer,
    Model,
    ReLU,
    Sigmoid,
)


def main():
    args = training_options(__doc__, epochs=20, default="auto")
    data = load_breast_cancer()
    X, y = data.data, data.target.reshape(-1, 1)
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)

    model = Model(seed=42)
    model.add(DenseLayer(30, 64, init="he", seed=1))
    model.add(ReLU())
    model.add(DenseLayer(64, 1, init="xavier", seed=2))
    model.add(Sigmoid())
    model.set(
        loss=BinaryCrossEntropy(),
        optimizer=Adam(learning_rate=0.01, decay=1e-4),
        metrics={"accuracy": Accuracy()},
    )

    model.fit(
        X_train,
        y_train,
        epochs=args.epochs,
        batch_size=32,
        shuffle=True,
        monitor=example_monitor(args),
        validation_data=(X_val, y_val),
    )
    if args.monitor == "off":
        loss, metrics = model.evaluate(X_val, y_val)
        print(f"Validation loss {loss:.5g}", metrics)


if __name__ == "__main__":
    main()
