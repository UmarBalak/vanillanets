"""Binary classification with live, sampled training observability.

Install example dependencies with ``pip install scikit-learn`` and
``pip install "vanillanets[monitor]"``. The monitor falls back to a lightweight
terminal line when Rich is unavailable.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from vanillanets import (
    Adam,
    Accuracy,
    BinaryCrossEntropy,
    DenseLayer,
    HealthCheck,
    LayerStats,
    LiveMonitor,
    Model,
    ReLU,
    Sigmoid,
)

data = load_breast_cancer()
X, y = data.data, data.target.reshape(-1, 1)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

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

history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    shuffle=True,
    print_every=0,
    validation_data=(X_test, y_test),
    callbacks=[
        LiveMonitor.from_config(),
        LayerStats(every=25, track_update_ratio=False),
        HealthCheck(every=25, action="record"),
    ],
)

test_loss, test_metrics = model.evaluate(X_test, y_test)
print(f"\nTest loss: {test_loss:.4f}; accuracy: {test_metrics['accuracy']:.4f}")
