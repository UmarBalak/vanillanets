"""Handwritten-digit classification with Rich terminal monitoring."""

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from vanillanets import (
    Adam,
    Accuracy,
    CategoricalCrossEntropy,
    ConfusionMatrix,
    DenseLayer,
    HealthCheck,
    LiveMonitor,
    Model,
    ReLU,
    Softmax,
)

X, y = load_digits(return_X_y=True)
X = X / 16.0
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = Model(seed=42)
model.add(DenseLayer(64, 128, init="he", seed=1))
model.add(ReLU())
model.add(DenseLayer(128, 10, init="xavier", seed=2))
model.add(Softmax())
model.set(
    loss=CategoricalCrossEntropy(),
    optimizer=Adam(learning_rate=0.01, decay=1e-4),
    metrics={"accuracy": Accuracy()},
)

model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=64,
    shuffle=True,
    print_every=0,
    validation_data=(X_test, y_test),
    callbacks=[
        LiveMonitor.from_config(),
        HealthCheck(every=50, action="record"),
    ],
)

test_loss, test_metrics = model.evaluate(X_test, y_test)
print(f"\nTest loss: {test_loss:.4f}; accuracy: {test_metrics['accuracy']:.4f}")
print("\nConfusion matrix (rows=true, columns=predicted):")
print(ConfusionMatrix().calculate(model.predict(X_test), y_test, num_classes=10))
