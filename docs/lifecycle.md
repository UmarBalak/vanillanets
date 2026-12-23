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

See [Monitoring in the IDE](monitoring.md) for the current VS Code extension,
notebook display, interactive inspection, timing breakdown and digits benchmarks.

Use `LiveMonitor` to see training progress and sampled network behavior.

```python
model.fit(
    X,
    y,
    epochs=20,
    batch_size=32,
    monitor=True,
)
```

Interactive terminals with Rich show a live progress bar, metrics, a loss
trend, sampled layer statistics, and health findings. The terminal layout
reduces detail on smaller displays. Redirected output and environments without
Rich receive plain-text progress and a final summary. Use
`monitor.detail.full_layer_table = true` for the complete layer table in the
final output.

| Profile | Collection |
| --- | --- |
| `basic` | Loss, configured metrics, learning rate, timing, and numerical checks on each step. |
| `learning` | Basic observations plus sampled input, target, prediction, activation, gradient, and update statistics. |
| `efficient` | Balanced display with 50-step layer and update sampling, optimizer state and up to four refreshes per second by default. |
| `interactive` | Learning-style display with 50-step layer and update sampling, display eligibility every five steps and up to four refreshes per second. |
| `debug` | Learning observations with more frequent sampling, optimizer state on update samples, and per-stage timing. |

`balanced` remains the default for existing configurations. The `minimal` and
`detailed` presets are also available. Histograms are available with any
profile that collects detailed observations.

### Observation lifecycle

The training engine calls collectors at the stages where the values exist.
Collectors consolidate their results into a snapshot, the diagnostic analyzer
attaches evidence, and the presenter passes display values to either terminal
renderer. A step snapshot includes the run ID, global step, run-relative step,
epoch, batch, and stage. Validation runs after the training updates for the
epoch.

- Inputs and targets are observed before forward propagation. Classification
  targets expose the fraction or mean target mass per class for categorical
  cross-entropy, or mean positive target per output for binary cross-entropy.
  Regression targets use descriptive tensor statistics.
- Layer activations and prediction statistics come from the training forward
  pass. Batch loss and metrics describe those predictions and the parameters
  that produced them. Custom losses can expose component scalars with a
  read-only `monitoring_components()` method called after loss calculation
  on sampled batches.
- `activation_gradient` is the gradient with respect to a layer's **input**.
  In the fused Softmax and cross-entropy path, the last layer's input gradient
  is the logit gradient. Weight and bias gradients are named separately.
  Training observers read gradients before general backward-end callbacks.
  A gradient-clipping callback may transform those gradients before the optimizer
  uses them.
- For sampled updates, the monitor copies parameters directly before the
  optimizer runs and measures the difference after it runs. Optimizer velocity
  or moments are observed after the update where supported. Custom optimizers
  can expose a read-only mapping of state arrays through
  `monitoring_state(layer, parameter_name)`.
- Epoch loss is the sample-weighted mean of batch means. A custom loss that
  declares `reduction = "sum"` contributes its batch sums to the epoch mean
  per sample. Batch snapshots keep the original reduction. Validation loss
  uses the same normalization as epoch loss. An epoch snapshot can reference
  layer observations from an earlier step, with their original step numbers.

`TensorStats` records shape, dtype, element count, and non-finite count.
Mean, population standard deviation, minimum, maximum, and norms use the
finite real entries. The finite fraction uses the full tensor size. The zero
fraction uses the finite entries. The L2 norm is the square root of the sum
of squares. RMS is the square root of the mean of squares and supports
comparisons across tensor sizes. Missing or unsupported measurements are
`None`. Histograms contain bin edges and finite-entry counts.

The update ratio is `||after - before||₂ / (||before||₂ + 1e-12)`. For
near-zero prior norms the ratio is unavailable, while the absolute update
magnitude is still recorded. Softmax confidence is the mean largest predicted
probability. Entropy is the mean of `-sum(p * log(p))` across examples.
ReLU activity distinguishes a batch's zero fraction from units that have
stayed inactive across sampled batches.

### Inspecting and recording a run

```python
monitor = LiveMonitor(profile="learning", render=False, record_to="training.jsonl")
model.fit(X, y, epochs=20, batch_size=32, print_every=0, callbacks=[monitor])

summary = monitor.summary
latest = monitor.latest_snapshot
layers = monitor.latest_layers
step = monitor.snapshot_at(25)
loss_points = monitor.metric_history["loss"]
findings = monitor.findings
```

`snapshot_at(step)` uses a global step and returns `None` once that snapshot
has been evicted. Request `stage="epoch_end"` for an epoch record at that step.
On unsampled updates the snapshot's `layers` tuple is empty. The latest sampled
layer data remains available through `latest_layers`. Inspect the
`parameters` tuple on a layer by name. Parameterless layers expose an empty
tuple. Snapshot mappings are read-only and `to_dict()` produces an exportable
copy.

Metric history uses run-relative step positions and bounded compaction that
preserves endpoints, extremes, and evidence of non-finite values. Recent
step and epoch snapshots share a configurable bounded buffer. Findings are
retained within a separate limit and aggregate repeat occurrences. The
`History` returned by `fit` continues to retain full scalar history.

`record_to` appends JSON Lines with a run ID on each step and epoch record
and a final `train_end` record. Non-finite scalars become JSON `null`, with
counts and findings carrying the numerical evidence. The recorder flushes on
completion, early stopping, failures, and keyboard interruptions. The summary
includes the latest completed batch and epoch and any partial step that
collected observations before an error. Records contain summaries of inputs,
targets, and tensors. For explicit raw parameter, gradient, and optimizer
state capture, use the existing `TrainingRecorder` with both a snapshot count
and a byte budget, for example
`TrainingRecorder(every=10, max_snapshots=20, max_bytes=8_000_000)`.

`LiveMonitor` has its own collection and advisory diagnostics. Standalone
`LayerStats` and `HealthCheck` still collect independently when attached to the
same run. `HealthCheck(action="stop")` remains an explicit training control.

### Sampling and diagnostics

```toml
[monitor.observations]
layer_every = 10
update_every = 50
diagnostic_every = 1
history_size = 80
finding_limit = 80
validation_every = 1
histogram_bins = 0

[monitor.diagnostics]
persistence_steps = 20
weak_gradient_threshold = 1e-8
gradient_flow_ratio = 0.01
exploding_gradient_threshold = 1e3
dead_relu_threshold = 0.9
saturation_threshold = 0.95
large_update_threshold = 0.1
negligible_update_threshold = 1e-8
spike_factor = 5.0
min_loss_spike = 1e-3
min_improvement = 1e-6
convergence_window = 20
```

Detailed profiles sample the first and final planned steps and the configured
run-relative intervals. An update sample also includes a layer sample. When
an early stop is requested after a batch update, the latest detailed sample
may precede the last completed batch. `detailed`, `optimizer_state`, and
`stage_timing` within `monitor.observations` control those capabilities.
Stage timers cover the training operation itself. Overall elapsed time and
throughput include observation and output overhead. Throughput and ETA exclude
interactive inspection time. Elapsed wall time includes it.

Numeric health checks run each step. `diagnostic_every` controls scalar
diagnostics and sets a minimum gap between detailed diagnostic evaluations
when a fresh layer sample exists. `monitor.sampling.every` and
`refresh_per_second` control output cadence independently of observation
collection. `validation_every` requests validation at run-relative epoch
intervals when validation data is supplied. A value of zero leaves validation
to the trainer's existing print schedule and other callbacks.

A non-finite value is direct evidence. Threshold findings are heuristics.
Weak gradient flow requires both small layer-input RMS and a small ratio
relative to the final layer across successive evaluated samples. For ReLU
inactivity, the same units must be inactive across sampled batches. Sigmoid
and tanh saturation considers outputs within 0.05 of their limiting values.
For a final sigmoid paired with binary cross-entropy, the same statistic
describes prediction confidence. The saturation warning applies to other
sigmoid layers. A batch loss spike must also exceed `min_loss_spike` above
the recent mean.
Update warnings compare relative movement with configurable thresholds.
The loss trend tracks a rolling mean, change over the window, best loss,
and observations since a meaningful improvement. A rising validation loss
alongside a falling training loss over consecutive validation comparisons
can indicate overfitting. The terminal displays the finding and its observed
step. Programmatic findings include the measured value, reference threshold,
and occurrence and persistence information.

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

A project config can override a profile with these settings. Generated files
leave most settings commented so the selected profile supplies their defaults.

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

## Monitoring performance

Run the local benchmark from the repository root.

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
python -m examples.benchmark_monitoring
```

The historical reference measurements below predate the current digits
optimizations. See [current digits results](monitoring.md#performance).
One Windows run with Python 3.11.5 and NumPy 2.4.6 used 1,024 samples, a
128-unit hidden layer, batches of 32, and 480 updates. Wall time is the median
of five interleaved trials. Peak memory comes from a separate traced run
and includes the trainer and monitor allocations. The benchmark formats
plain-text output and discards the resulting text.

| Profile | Wall time (s) | Time relative to off | Peak traced memory (MiB) | Snapshots | Metric points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0.267 | 1.00× | 2.59 | 0 | 0 |
| Basic | 0.380 | 1.42× | 2.75 | 80 | 332 |
| Learning | 0.471 | 1.76× | 2.96 | 80 | 601 |
| Debug | 0.618 | 2.31× | 3.27 | 80 | 960 |
| Balanced | 0.464 | 1.74× | 2.89 | 80 | 332 |
| Minimal | 0.369 | 1.38× | 2.71 | 80 | 89 |
| Detailed | 0.456 | 1.71× | 2.97 | 80 | 601 |

For this workload, the observed budgets were about 1.5× time for Basic,
1.8× for Learning, and 2.4× for Debug, with less than 0.7 MiB of additional
traced memory. The profile had a larger effect when training steps were
short. With a 512-unit hidden layer, peak traced memory ranged from
20.69 MiB without monitoring to 23.26 MiB in Debug. Histograms and JSON Lines
recording were disabled in both benchmarks.

## Running examples

The model examples require scikit-learn. After installing it, run an
example from the repository root:

```powershell
uv run --extra monitor python examples\regression.py
```

Binary classification uses `monitor=True` to read the configured profile.
Regression uses `monitor="efficient"`. Passing a profile name to fit
overrides the configured profile while retaining explicit settings such
as `observations.layer_every`. The digits example uses the built-in
`interactive` profile with file and environment overrides disabled.

The multiclass example uses the public handwritten digits dataset bundled
with scikit-learn. It uses 16 examples per batch so the difficulty of each
batch is visible in the loss and accuracy readings. The live charts apply
a 20-batch exponential moving average to the training curves. The metric
table shows the actual batch readings, and validation markers remain at
their measured steps. Debug also shows the range of plotted values in each
column. The finished charts stay with the results table and held-out test
metrics. [Handwritten digits dataset](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html)

```powershell
uv run --isolated --python 3.11 --extra monitor --with scikit-learn python -m examples.multiclass_classification
```

The default delay is zero. Pass `--delay 0.05` for more time to read live
updates. This deliberate delay counts toward ETA. Interactive pauses from
`--inspect-step N` count toward elapsed time only. The digits example samples
layers and parameter updates every 50 steps plus the first and last steps.
Pass `--details` for the first 12 batch readings and the test confusion matrix.
