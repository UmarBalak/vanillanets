# VanillaNets v1.5.0

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue)](https://www.python.org/downloads/)
[![NumPy](https://img.shields.io/badge/dependency-numpy%201.23%2B-green)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Status: Beta](https://img.shields.io/badge/status-beta-yellow)]()

**A transparent, NumPy-only neural network library designed for learning and experimentation.**

Documentation: [User lifecycle](docs/lifecycle.md)

**Shell convention:** command blocks are **PowerShell** unless explicitly
labeled **CMD**. This README currently contains no CMD-specific commands.

VanillaNets is a from-scratch implementation of core neural network components using only Python and NumPy. Every component is written explicitly with clarity prioritized over convenience, making the entire system transparent, easy to inspect, and perfect for understanding how neural networks operate under the hood.

Whether you're a student learning fundamentals, a researcher prototyping new ideas, or an educator building curriculum, VanillaNets provides a crystal-clear window into neural network mechanics without framework abstractions.

---

## Features

### Core Architecture
* **Dense Layers** - Fully connected layers with efficient forward and backward passes
* **Advanced Weight Initialization** - He, Xavier (Glorot), normal and uniform distributions for optimized training
* **Flexible Bias Initialization** - Zeros or small positive constants to reduce dead units

### Activation Functions (with derivatives)
* Linear, ReLU & LeakyReLU
* Tanh & Sigmoid
* Softmax (with fused Softmax+CrossEntropy backward pass optimization, applies to both one-hot and integer labels)

### Loss Functions
* Binary Cross-Entropy (for binary classification)
* Categorical Cross-Entropy (for multiclass classification) - accepts sparse, one-hot, and soft targets
* Mean Squared Error (for regression)

### Optimizers
* **SGD** - Stochastic Gradient Descent with momentum and learning rate decay
* **Adam** - Adaptive Moment Estimation with adaptive learning rates per parameter

### Metrics & Evaluation
* **Classification:** Accuracy, Precision, Recall, F1 Score, Confusion Matrix
* **Regression:** R² Score, Mean Absolute Error (MAE), Root Mean Squared Error (RMSE)

### Model API
* Sequential model building (`model.add()`)
* Flexible metrics interface (single metric or multiple metrics as dict/list)
* Training with `fit()` and optional validation data
* Inference with `predict()`
* Batch evaluation with `evaluate()`
* Inspection with `trace()`, `per_sample_loss()`, and `summary()`
* Safe NPZ/JSON model persistence with `save()` and `Model.load()`

### Inspection and Training Controls
* Per-parameter optimizer previews via `describe_step()`
* `TrainingRecorder`, `LayerStats`, and `HealthCheck` callbacks
* `EarlyStopping`, `LearningRateScheduler`, and `Checkpoint` callbacks
* Numerical `check_gradients()` utility for verifying backpropagation

`Model.load()` restores the saved architecture and parameter arrays, then creates
a fresh optimizer. Optimizer moment/velocity state and training counters are not
serialized, so a loaded model starts with empty optimizer state.

### Configurable CLI Monitoring
* `ConsoleMonitor` for scrollable terminal summaries
* `LiveMonitor` for a configurable Rich terminal panel with a lightweight fallback
* Scope controls for epochs, batches, and sampled steps
* Detail levels (`minimal`, `normal`, `detailed`, `debug`) and concept focus
* Automatically generated per-user and project TOML configs

Choose `basic` for scalar progress and numerical checks, `learning` for
sampled layer activations, gradients, and parameter updates, or `debug` for
more frequent sampling, optimizer state, and stage timing.

```python
history = model.fit(X, y, epochs=20, batch_size=32, monitor=True)
```

`monitor=True` loads the configured monitor and handles progress printing.
For a focused view, try `monitor="learning"`. Follow loss and configured
metrics, then open **Inspector** in VS Code or a notebook to see how a
single example contributes to a batch gradient. In an interactive Rich
terminal press **?** for help or **W** for the weight calculation.
For fast batches, `monitor="efficient"` samples layers and weight updates
every 50 steps while keeping per-step metrics and numerical checks.
Pass an instance to customize monitoring or access observations after training.

```python
monitor = LiveMonitor(profile="interactive", record_to="training.jsonl")
history = model.fit(X, y, epochs=20, batch_size=32, monitor=monitor)
monitor.latest_snapshot
monitor.latest_layers
monitor.summary
```

In a Rich terminal, press **Space** to pause at the next optimizer update.
Use **F** for predictions, **B** for gradient flow, **W** for the weight update,
**G** for charts and **D** for diagnostics. **N** advances one update.
**Esc** or **Space** resumes training. Use `inspect_steps=(2, 80)` to schedule
pauses. In notebooks the same callback updates an inline display automatically.

**Umar Balak, creator of VanillaNets**

> I recommend VS Code for VanillaNets because the VanillaNets Monitor extension lets you follow training right beside your code. In the Inspector, you can check a prediction against its target, see the batch gradient for a selected weight, and compare that weight before and after the optimizer update.
>
> If you prefer Google Colab or Jupyter, you can train and monitor your model directly in a notebook cell with `monitor=True`.

See [choosing a workspace](docs/monitoring.md#choosing-a-workspace).

### Inspect handwritten digits in VS Code

The digits demo lives in the repository's `examples/` directory. The PyPI
package doesn't include it. You only need to clone the repository for the demo.

1. Clone the repository and open its root folder in VS Code.

   ```sh
   git clone https://github.com/UmarBalak/vanillanets.git
   cd vanillanets
   code .
   ```

2. Install [VanillaNets Monitor by Umar Balak](https://marketplace.visualstudio.com/items?itemName=UmarBalak.vanillanets-monitor)
   and run **VanillaNets: Open Training Monitor** from the Command Palette.
3. In the new **VanillaNets** terminal, activate your Python environment.
   From the repository root (the folder containing `pyproject.toml` and
   `examples/`), install the demo dependencies and run the example.

   ```sh
   python -m pip install -e ".[monitor]" scikit-learn
   python -m examples.multiclass_classification
   ```

The panel reads the latest
frame from a temporary folder dedicated to that terminal. Use **Overview** for
epoch or step charts, **Network** for layer distributions, **Inspector** for
the latest 24 captured updates, and **Diagnostics** for findings. The editor
captures step 1 automatically. Add `--inspect-step 2 --inspect-step 80` to
the digits command to capture and pause at additional updates. Passing
`image_shape=(8, 8)` to the monitor includes the first sample of each inspected
batch as a grayscale image in the local panel. This is opt-in for your own data.
Closing the panel removes the folder. Rebuild with `npx @vscode/vsce package --no-dependencies`
inside `vscode/`.

The digits example runs at full speed by default. This command slows it down
and pauses at two updates.

```powershell
python -m examples.multiclass_classification --delay 0.02 --inspect-step 2 --inspect-step 80
```

The final report splits wall time into training, monitor callbacks, deliberate
delay and inspection pauses. See the [current monitoring guide](docs/monitoring.md)
for the VS Code views, keyboard controls, public API, timing definitions,
performance results and limitations.

Set `render=False` to collect observations without terminal output. See the
[monitoring guide](docs/lifecycle.md#cli-monitoring) for sampling, diagnostics,
recording, and performance measurements.

Create the per-user and project monitoring configs:

```powershell
uv run python -m vanillanets monitor init
uv run python -m vanillanets monitor show
uv run python -m vanillanets monitor validate
```

The user config is stored in the platform config directory. The first
`LiveMonitor` use also creates `.vanillanets.toml` in the current project,
so users do not need to create project config manually. The
`monitor.bootstrap.auto_init` setting controls this behavior; a Python
`LiveMonitor(auto_init=...)` argument overrides it. Config precedence is
built-in defaults, per-user config, project config, environment variables,
then Python API overrides.

`.vanillanets.toml` is generated local configuration and is ignored by Git.
The shipped `vanillanets/monitoring/default.toml` remains the built-in
template.

```toml
[monitor]
profile = "balanced"
refresh_per_second = 20

[monitor.scope]
epochs = true
batches = true
steps = true

[monitor.detail]
level = "normal"
metrics = "all"
loss_history = true
learning_rate = true
eta = true
health = true

[monitor.focus]
concepts = ["loss", "optimization", "metrics", "validation", "health"]
metrics = []

[monitor.sampling]
every = 5
history_size = 80

[monitor.bootstrap]
auto_init = true
```

Use the same configuration from Python:

```python
monitor = LiveMonitor.from_config(
    profile="detailed",
    focus=["loss", "optimization"],
    every=5,
)
```

### Performance Optimizations
* Fused Softmax + Categorical Cross-Entropy backward pass (faster training), including sparse and soft categorical targets
* Efficient NumPy vectorization throughout
* Memory-conscious layer implementations

---

## Installation

### From PyPI (Recommended)

Install directly from PyPI:

```powershell
pip install vanillanets
```

For the Rich live terminal interface:

```powershell
pip install "vanillanets[monitor]"
```

### From Source

Clone the repository and install in development mode:

```powershell
git clone https://github.com/UmarBalak/vanillanets.git
cd vanillanets
pip install -e .
```

Or install with development dependencies:

```powershell
pip install -e ".[dev]"
```

### Requirements

- **Python:** 3.9 or higher
- **NumPy:** 1.23+ (for efficient numerical computation)

### Verify Installation

```python
import vanillanets
print(f"VanillaNets {vanillanets.__version__} installed successfully!")

# Import core components
from vanillanets import Model, DenseLayer, SGD, Adam
from vanillanets.activations import ReLU, Sigmoid
from vanillanets.losses import BinaryCrossEntropy
from vanillanets.metrics import Accuracy

print("✓ All modules imported successfully!")
```

---

## Quick Start

### Example 1: Binary Classification

```python
from vanillanets import Model, DenseLayer, Adam
from vanillanets.activations import ReLU, Sigmoid
from vanillanets.losses import BinaryCrossEntropy
from vanillanets.metrics import Accuracy

# Build model
model = Model()
model.add(DenseLayer(30, 64))
model.add(ReLU())
model.add(DenseLayer(64, 1))
model.add(Sigmoid())

# Compile with loss, optimizer, and metrics (auto-finalizes)
model.set(
    loss=BinaryCrossEntropy(),
    optimizer=Adam(learning_rate=0.01),
    metrics={'accuracy': Accuracy()}
)

# Train the model (returns History; printed training metrics are computed before the update)
history = model.fit(
    X_train, y_train, epochs=100, batch_size=32, shuffle=True,
    print_every=10, validation_data=(X_val, y_val),
)

# Evaluate on test set
loss, metrics = model.evaluate(X_test, y_test)
print(f"Test Loss: {loss:.4f}, Accuracy: {metrics['accuracy']:.4f}")

# Make predictions
predictions = model.predict(X_new)
```

### Example 2: Multiclass Classification

```python
from vanillanets import Model, DenseLayer, SGD
from vanillanets.activations import ReLU, Softmax
from vanillanets.losses import CategoricalCrossEntropy
from vanillanets.metrics import Accuracy

# Build model
model = Model()
model.add(DenseLayer(784, 128))
model.add(ReLU())
model.add(DenseLayer(128, 64))
model.add(ReLU())
model.add(DenseLayer(64, 10))
model.add(Softmax())

# Compile (SGD defaults to learning_rate=0.01)
model.set(
    loss=CategoricalCrossEntropy(),
    optimizer=SGD(learning_rate=0.01, momentum=0.9),
    metrics={'accuracy': Accuracy()}
)

# Train
model.fit(X_train, y_train, epochs=50, print_every=5)
```

### Example 3: Regression

```python
from vanillanets import Model, DenseLayer, Adam
from vanillanets.activations import Linear, ReLU
from vanillanets.losses import MeanSquaredError
from vanillanets.metrics import RMSE, MAE

# Build model
model = Model()
model.add(DenseLayer(8, 64))
model.add(ReLU())
model.add(DenseLayer(64, 1))
model.add(Linear())

# Compile with multiple metrics
model.set(
    loss=MeanSquaredError(),
    optimizer=Adam(learning_rate=0.01),
    metrics={'rmse': RMSE(), 'mae': MAE()}
)

# Train and evaluate
model.fit(X_train, y_train, epochs=100, validation_data=(X_val, y_val))
loss, metrics = model.evaluate(X_test, y_test)
print(f"Test RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}")
```

---

## Examples

Full working examples included:
* `binary_classification.py` - Breast cancer classification
* `multiclass_classification.py` - Handwritten digit recognition
* `regression.py` - California housing price prediction

Run any example:
```powershell
python binary_classification.py
python multiclass_classification.py
python regression.py
```

---

## Testing

Run the comprehensive test suite (requires pytest):

```powershell
pip install pytest
pytest tests/ -v
```

Or run tests with coverage:

```powershell
pip install pytest pytest-cov
pytest tests/ -v --cov=vanillanets
```

### Test Coverage

Comprehensive unit and integration tests cover:
- ✓ All activation functions (Linear, Sigmoid, ReLU, LeakyReLU, Tanh, Softmax) and their derivatives
- ✓ All loss functions (BCE, CCE, SparseCCE, MSE) with gradient validation, including SparseCCE inheritance from CCE for both forward and backward
- ✓ Dense layer forward/backward passes
- ✓ Optimizer updates (SGD momentum, Adam adaptive rates)
- ✓ Fused Softmax+CrossEntropy optimization
- ✓ All metrics (classification & regression)
- ✓ Model training, evaluation, and prediction workflows
- ✓ Edge cases and numerical stability

---

## Design Philosophy

VanillaNets is built on the principle that **understanding requires transparency**:

- **No magic** ✓ Every computation is explicit; no hidden state or black-box frameworks
- **Learn by reading** ✓ Source code is the primary documentation
- **Experimentation-friendly** ✓ Modify any component without framework constraints
- **Pure NumPy** ✓ No external dependencies beyond NumPy for core functionality
- **Production-ready** ✓ Full test coverage, efficient implementations, stable API

## Use Cases

- **Education:** Perfect for coursework on neural networks and deep learning
- **Research Prototyping:** Experiment with new loss functions, activations, or optimization strategies
- **Interview Prep:** Implement solutions from scratch during ML engineering interviews
- **Curriculum Development:** Build course materials with fully transparent implementations
- **Algorithmic Learning:** Understand backpropagation, gradient descent, and optimizer mechanics

---

## Project Status

### v1.5.0 - Beta

* Follow one weight from its first example contribution to the batch gradient and optimizer update.
* Use `monitor="learning"` for a focused view or `monitor="interactive"` for the full charts.
* Switch between live notebook tabs with `pip install "vanillanets[notebook]"`.
* Pair with VanillaNets Monitor 0.4.0 in VS Code, or press `?` in a supported Rich terminal.
* See the [monitoring guide](docs/monitoring.md) for example commands and compatibility notes.

### v1.4.0 - Beta

* Enable monitoring with `model.fit(..., monitor=True)` or choose a named profile.
* Inspect predictions, gradients and optimizer updates on selected steps.
* Follow training in the terminal, notebook or optional VS Code panel.
* Use `monitor="efficient"` for 50-step layer sampling with per-step numerical checks.
* See the [release notes](https://github.com/UmarBalak/vanillanets/releases/tag/v1.4.0) for installation and compatibility details.

### v1.3.0 - Beta

**Fully Implemented & Tested:**

* ANSI `ConsoleMonitor` and optional Rich `LiveMonitor` terminal views
* Configurable scope, detail, concept focus, profiles, and TOML bootstrap
* Removal of the `activation=` constructor argument and legacy optimizer hooks
* 150 regression and integration tests

### Earlier capabilities

**Fully Implemented & Tested:**
- ✓ Dense layer implementation with He, Xavier, normal, and uniform weight initialization
- ✓ All activation functions with proper gradient computation (Linear, ReLU, LeakyReLU, Tanh, Sigmoid, Softmax)
- ✓ All loss functions with backward passes (BCE, CCE, SparseCCE, MSE) - SparseCCE is a thin subclass of CCE, sharing its forward/backward
- ✓ SGD optimizer with momentum and learning rate decay
- ✓ Adam optimizer with adaptive learning rates
- ✓ Comprehensive metrics suite (Accuracy, Precision, Recall, F1, Confusion Matrix, R², MAE, RMSE)
- ✓ Full Model API (add, set, finalize, predict, evaluate, fit)
- ✓ Fused Softmax+CrossEntropy optimization for faster training
- ✓ Extensive test coverage (50+ test cases)
- ✓ Complete example applications (binary classification, multiclass classification, regression)
- ✓ Validation data support during training

### Future Enhancements (Post-v1.0)
- Convolutional (Conv2D) layers with pooling
- Recurrent layers (LSTM, GRU)
- Batch normalization and layer normalization
- Dropout regularization
- Custom layer support through base class
- Learning rate scheduling
- Distributed training utilities (multi-GPU)
- Quantization and pruning support

---

## License

MIT License - See [LICENSE](LICENSE) for full details.

You are free to use, modify, and distribute this software for any purpose (commercial or personal) with proper attribution.

---

## Acknowledgments

VanillaNets was built with a singular mission: to demystify neural networks for learners everywhere. This library stands on the shoulders of foundational work in deep learning by pioneers like Yann LeCun, Geoffrey Hinton, Yoshua Bengio, and the broader machine learning community.

Special thanks to:
- The NumPy team for creating an incredible numerical computing foundation
- All educators who emphasize understanding over black-box frameworks
- Contributors and users who provide feedback and improvements

## Citation

If you use VanillaNets in your research or teaching, please cite:

```bibtex
@software{vanillanets2026,
  title={VanillaNets: A Transparent Neural Network Library},
  author={Umar Balak},
  year={2026},
  url={https://github.com/UmarBalak/vanillanets}
}
```

---

## Resources & References

### Recommended Reading
- **Neural Networks from Scratch in Python**, co-authored by Harrison Kinsley and Daniel Kukieła
- **Deep Learning** by Goodfellow, I., Bengio, Y., & Courville, A.
- **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow, 3rd Edition** by Aurélien Géron


### Related Projects
- [NumPy](https://numpy.org/) - Our computational foundation
- [3blue1brown Neural Network Series](https://www.youtube.com/watch?v=aircAruvnKk) - Visual learning guide

---

**Built with ❤️ for learners by learners.**
