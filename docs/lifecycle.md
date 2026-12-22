# VanillaNets lifecycle for users

This guide explains what happens when you install VanillaNets, build a model,
run training, and configure the CLI monitor.

**Shell convention:** every command block in this guide is **PowerShell**.
No command is intended for Windows CMD.

## Installation

Install the core library:

```powershell
pip install vanillanets
```

The core install includes NumPy and the VanillaNets package. It does not
create user or project configuration files.

Install the Rich terminal interface when you want the live panel:

```powershell
pip install "vanillanets[monitor]"
```

The examples use scikit-learn. Install it separately when you want to run an
example:

```powershell
pip install scikit-learn
```

## Importing VanillaNets

```python
from vanillanets import (
    Adam,
    DenseLayer,
    Linear,
    MeanSquaredError,
    Model,
    ReLU,
)
```

Importing does not start training or create configuration files.

## Building a model

```python
model = Model(seed=42)
model.add(DenseLayer(8, 64, init="he", seed=1))
model.add(ReLU())
model.add(DenseLayer(64, 1, init="xavier", seed=2))
model.add(Linear())

model.set(
    loss=MeanSquaredError(),
    optimizer=Adam(learning_rate=0.01),
)
```

The model contains layers, an optimizer, a loss, and optional metrics.

## Training lifecycle

`Model.fit()` performs this sequence:

```text
fit()
  -> on_train_begin()
  -> for each epoch:
       on_epoch_begin()
       -> for each batch:
            forward
            on_forward_end()
            loss and metrics
            on_loss_end()
            backward
            on_backward_end()
            optimizer update
            on_update_end()
       validation when requested
       on_epoch_end()
  -> on_train_end()
  -> return History
```

The returned `History` contains epoch and step records.

## CLI monitoring

Use `LiveMonitor` for a Rich terminal panel:

```python
from vanillanets import LiveMonitor

model.fit(
    X,
    y,
    epochs=20,
    batch_size=32,
    print_every=0,
    callbacks=[LiveMonitor()],
)
```

If Rich is not installed, `LiveMonitor` automatically uses a compact terminal
fallback. It remains CLI-only and never opens a browser or dashboard.

## Monitoring configuration

The first `LiveMonitor()` use creates:

- `%APPDATA%\vanillanets\monitor.toml` on Windows
- `.vanillanets.toml` in the current project directory

Configuration precedence is:

1. Built-in defaults
2. Per-user config
3. Project config
4. Environment variables
5. Python API overrides

The generated project config has this shape:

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

The `auto_init` setting controls automatic config creation:

- `true`: create missing configs
- `false`: do not create missing configs

An explicit Python argument overrides the file:

```python
LiveMonitor(auto_init=False)
LiveMonitor.from_config(auto_init=True)
```

When `focus.metrics` is non-empty, it filters the metrics shown even when
`detail.metrics="all"`. Use `detail.metrics="selected"` when you want the
selection behavior to be explicit.

Detail levels affect precision:

- `normal`: compact metric precision
- `detailed`: higher precision and separate validation details
- `debug`: highest precision and sample count

## Monitoring CLI

Create both configs explicitly:

```powershell
python -m vanillanets monitor init
```

Inspect or validate the effective config:

```powershell
python -m vanillanets monitor show
python -m vanillanets monitor validate
```

## Running examples

The repository examples require scikit-learn. After installing it, run an
example from the repository root:

```powershell
uv run --extra monitor python examples\regression.py
```

The regression, binary classification, and multiclass classification examples
use `LiveMonitor.from_config()` with no API overrides. Editing
`.vanillanets.toml` changes the examples' scope and detail.
