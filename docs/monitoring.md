# Monitoring in the IDE

This guide covers the current source tree and VanillaNets Monitor for VS Code
0.4.0. The Python package and the extension have separate version numbers.

## Follow one update

```python
history = model.fit(X_train, y_train, epochs=12, batch_size=16,
                    validation_data=(X_val, y_val), monitor="learning")
```

The focused view keeps loss and configured metrics visible. In VS Code,
select **Inspect update**. In a notebook, open **Inspector** and expand
**How this weight changed**. In an interactive Rich terminal press **W**
to inspect the next update. The learning profile checks for a display
refresh every five steps, up to four times per second. Detailed measurements
default to steps 1, 50, 100 and so on, plus the final planned step. Requested
inspections still run at their exact steps. Numerical checks run every step.

For a dense weight connecting input i to output j, the first example's
contribution is `inputs[0, i] * grad_output[0, j]`. The output gradient
already includes the loss reduction. The dot product in
[`DenseLayer.backward`](../vanillanets/layers.py) sums these contributions
over the batch. A zero contribution from one example can coexist with a
nonzero batch gradient. [Adam and SGD](../vanillanets/optimizers.py) use
that batch gradient and their optimizer state to update the weight.

The ReLU percentage counts zero output values across a sampled batch.
Persistent inactivity requires observing the same units across batches.
Use `monitor="interactive"` for full charts, or `monitor="debug"` for
additional timing and optimizer statistics. `monitor=True` keeps your configured
profile. `monitor=False` disables the monitor.

## Choosing a workspace

**Umar Balak, creator of VanillaNets**

> I recommend VS Code for VanillaNets because the VanillaNets Monitor extension lets you follow training right beside your code. In the Inspector, you can check a prediction against its target, see the batch gradient for a selected weight, and compare that weight before and after the optimizer update.
>
> If you prefer Google Colab or Jupyter, you can train and monitor your model directly in a notebook cell with `monitor=True`.

## Run the digits example

From the repository root in an activated Python environment, install the
editable library, Rich and scikit-learn. The digits dataset ships with
scikit-learn. Training runs locally.

```powershell
python -m pip install -e ".[monitor]" scikit-learn
python -m examples.multiclass_classification
python -m examples.multiclass_classification --monitor learning --delay 0.02
python -m examples.binary_classification --monitor interactive --epochs 20
python -m examples.regression --monitor efficient
python -m examples.multiclass_classification --inspect-step 2 --inspect-step 80
python -m examples.multiclass_classification --delay 0.02 --details
```

The default is 12 epochs with batches of 16, 79 updates per epoch and 948
updates in total. The stratified split has 1,257 training, 270 validation and
270 held-out examples. The model has 4,810 parameters and uses Adam at 0.004.
The measured reference run reached 99.84% training, 97.04% validation and
98.15% test accuracy. The last batch has nine examples, which explains
the final layer shapes starting with 9.

| Option | Behavior |
| --- | --- |
| `--monitor MODE` | All three examples accept `off`, `auto`, `minimal`, `basic`, `balanced`, `learning`, `efficient`, `interactive`, `detailed` and `debug`. Named profiles ignore local configuration overrides. `auto` uses configured settings. `off` skips the dashboard and cannot be combined with delay or inspection. |
| `--epochs N` | Positive epoch count, default 12. |
| `--delay S` | Optional seconds of sleep after each update, default 0. At 0.02 the requested wait totals 18.96 seconds. Actual sleep depends on OS scheduling. |
| `--inspect-step N` | Repeat for multiple one-based updates within the fit call. An unreached step produces no inspection. |
| `--details` | Add the first 12 batch readings and the test confusion matrix. Rows are actual digits and columns are predictions. |

Fast runs can finish before you switch tabs. Schedule an inspection for a
specific update, or add a small delay to follow the charts as they change.

## VS Code

If you installed the original GitHub VSIX, uninstall
`vanillanets.vanillanets-monitor` first. Both editions register the same command.

Install [VanillaNets Monitor by Umar Balak](https://marketplace.visualstudio.com/items?itemName=UmarBalak.vanillanets-monitor)
from the VS Code Marketplace or run the following command.

```powershell
code --install-extension UmarBalak.vanillanets-monitor
```

After an update, run **Developer: Reload Window**. Open **VanillaNets: Open
Training Monitor** from the command palette. Activate your environment in
the new VanillaNets terminal and run one of the example commands above.
The terminal handles training controls and shows compact progress. The panel
shows the data. Each view has a **How to read** disclosure.

| View | What to look for |
| --- | --- |
| Overview | Start with validation loss and accuracy. Steps uses a 20-batch exponential moving average for training. Epochs compares completed epochs. The table shows actual readings. Hover for the nearest available reading in each series and check its step. Log loss is available for positive losses. |
| Network | Select a layer to see shapes, parameter count, activation histogram, gradient RMS and available weight changes. Check the sampled step. Each bar is relative to the largest input-gradient RMS in that sample. |
| Inspector | Choose a recorded step to see its first example, batch loss, gradients and one measured optimizer update. The digits example includes the 8×8 image. |
| Diagnostics | Each finding groups repeated observations by code and location. Check the latest step, occurrence count, threshold and suggested investigation. A past spike can remain visible after training recovers. |

The accuracy gap is training accuracy minus validation accuracy at the same
epoch, in percentage points. A widening gap over several epochs warrants a
look at validation loss. Best values are selected independently. On the
reference run, validation accuracy peaked at epoch 11 and validation loss
reached its minimum at epoch 12.

The panel keeps the active tab during refresh. A pause banner offers a
shortcut to the exact captured update. Resume from the linked terminal.
Network statistics may describe an earlier sampled step. The Inspector
captures the requested update independently of layer sampling.

## Terminal, notebooks and logs

| Input | Action in a foreground Rich terminal |
| --- | --- |
| Space | Pause at an update boundary or resume. |
| ? | Pause and explain the current measurements. Press Space to resume. |
| N | Inspect the next optimizer update. |
| F / B / W | View forward outputs and predictions, backward gradients or the selected weight update. |
| G / D | Expand the graphs or inspect recent diagnostics. |
| Esc / Enter | Resume from a paused view. |
| S | Resume and skip remaining scheduled inspections. |
| Ctrl+C | Interrupt training and retain the partial run summary. |

Outside a linked panel, the interactive monitor previews step 1 automatically
without waiting. Explicitly selecting step 1 pauses there. Single-key input
requires a real interactive terminal with Rich and the default output stream.
Line-based terminals use Enter to continue and S followed by Enter to skip.
Redirected output prints requested inspections without waiting for input.
An IPython kernel with the default stream uses one updating inline display.
Notebook inspections update that display without blocking the kernel.

### Notebook dashboard in 1.5.0

Run `model.fit(..., monitor=True)` directly in a Jupyter or Colab cell. The
dashboard refreshes up to four times per second. Switch between Overview,
Network, Inspector and Diagnostics during training. The dashboard inherits
the notebook's foreground, background and available theme accents.
With ipywidgets and a widget-enabled frontend, the tab stays selected
across refreshes. Install with `%pip install "vanillanets[notebook]"` if needed.
Without ipywidgets, the HTML fallback can reset the tab on each refresh.
The live widget updates in place through completion. Reopening a saved run
requires a viewer that restores widget state. Some viewers strip styles or controls. Rerun the
cell in a trusted kernel to regenerate it.

Training curves use a 20-batch exponential moving average when enabled.
Positive loss spanning a factor of 20 or more uses a labeled logarithmic
axis. Validation points come from completed epochs. The results table uses
the actual run summary, so values can differ from the smoothed endpoints.

Use `monitor=LiveMonitor(inspect_steps=(2, 80))` to capture additional updates.
The inspector retains the latest 24 captures, newest first. Step numbers
refer to optimizer updates. Predictions describe the first example while
the selected gradient comes from the whole batch. Setting `image_shape=(8, 8)`
on the monitor embeds a normalized thumbnail of matching inputs. Clear the
output before sharing a notebook containing sensitive samples.

## Integrate a model

For automatic setup, enable the monitor on the fit call.

```python
history = model.fit(X_train, y_train, epochs=12, batch_size=16, monitor=True)
```

`True` calls `LiveMonitor.from_config()` and automatically suppresses
the trainer's periodic print callback. Other callbacks still run. Leaving
`monitor` off preserves the existing print and callback behavior. A monitor
can also be passed in `callbacks=[monitor]` as before. Choose one registration
method per fit. For settings and first-use configuration files, see the
[lifecycle guide](lifecycle.md#cli-monitoring).

For a held-out set, supply a pair of arrays. The library runs one evaluation
after successful training and includes loss and the configured metrics in
the final report.

```python
from vanillanets import LiveMonitor

monitor = LiveMonitor(profile="interactive", test_data=(X_test, y_test))
history = model.fit(X_train, y_train, validation_data=(X_val, y_val), monitor=monitor)
```

The `interactive` preset uses the digits example's sampling intervals. Set
`delay=0.02` on the monitor for optional pacing. The default is zero.
For the optional first-batch table and confusion matrix, call
`vanillanets.monitoring.print_classification_report(history, model.predict(X_test), y_test)`.
Use `completion_metrics` instead of `test_data` for custom result rows.

```python
from vanillanets import LiveMonitor

def evaluate_test(model):
    loss, metrics = model.evaluate(X_test, y_test)
    return {"Held-out test": {"loss": loss, **metrics}}

monitor = LiveMonitor(
    profile="learning",
    inspect_steps=(2, 80),
    completion_metrics=evaluate_test,
    record_to="training.jsonl",
)
model.fit(X_train, y_train, epochs=12, batch_size=16,
    validation_data=(X_val, y_val), monitor=monitor)
print(monitor.summary.to_dict())
```

Both `LiveMonitor` and `LiveMonitor.from_config` accept the inspection steps,
optional `image_shape` and completion callback. Use fractional accuracy values
such as 0.98. The callback receives the trained model once on completion.
Failed, interrupted and stopped runs skip it. Its rows appear in the report.
The recorded summary is finalized before that callback. Setting `render=False`
collects observations without displays or interactive pauses. The completion
callback still runs on success.

The selected matrix weight comes from the last eligible layer. With a single
categorical target, selection uses the target column when dimensions match.
The largest absolute finite batch gradient wins, with ties resolved by array
order. The gradient is read after update-begin callbacks such as clipping.
The displayed change is measured after the optimizer runs. Adam uses
bias-corrected moments. Momentum SGD includes the previous velocity.
Custom optimizers show the measured change where available. Different batches
usually have different first examples.

See [observation lifecycle](lifecycle.md#observation-lifecycle) for tensor
definitions, sampling, JSON Lines recording, diagnostics and configuration.

## Timing

The monitor reports wall time from observation startup through the end of
training. Imports, dataset loading, final rendering, post-fit evaluation
and the completion callback fall outside that interval.

| Summary field | Meaning |
| --- | --- |
| `duration_seconds` | Total monitored wall time, including waits. |
| `monitoring_seconds` | Time in this monitor's timed callbacks, including synchronous observation, rendering and panel publication. |
| `paused_seconds` | Time inside interactive inspection, including navigation and waiting for input. |
| `delay_seconds` | Measured deliberate sleep recorded by the monitor in `TrainingContext.delay_seconds`. |
| `training_seconds` | Remaining wall time after subtracting the preceding three components. Includes validation, batching, other callbacks and trainer bookkeeping. |

The four components are available in `monitor.summary.to_dict()` and the
final JSON Lines record. Displayed values are rounded. Throughput and ETA
exclude inspection pauses and include intentional pacing. Use the debug
profile for operation-specific forward, backward and update timers.

## Performance

### California housing regression

Run `python -m examples.regression` in the linked terminal. The example
uses `model.fit(..., monitor="efficient")` and reports validation once.
Its 20% split is used during training and is not an independent test set.

The efficient profile aligns detailed layer observations with parameter
updates at steps 1, 50, 100 and so on, plus the final planned step. It
retains optimizer state, activation histograms in the panel, validation,
per-batch scalar history and per-step non-finite checks. A transient
layer imbalance between samples can go unseen. Use `monitor="balanced"`
for 10-step layer sampling or set `[monitor.observations]` with
`layer_every = 1` for every step. Explicit settings override preset defaults.

Three alternating runs per setting used the same seed, 40 epochs, 3,760
updates, one OpenBLAS thread, an in-memory terminal and a temporary panel
directory. The table shows median reported times, excluding VS Code painting.

| Setting | Training | Monitor | Total |
| --- | ---: | ---: | ---: |
| Project configuration (balanced) | 2.795 s | 1.904 s | 4.699 s |
| Efficient | 2.581 s | 0.996 s | 3.577 s |

All six parameter arrays matched exactly in every pair. Validation loss
was 0.27054 and R² was 0.79412. Training time varied across trials, so
the full elapsed difference cannot be attributed to monitoring. Both
settings use incremental chart history and the optimized tensor summaries.

### Digits matched-work benchmark

On Windows with Python 3.11.5 and NumPy 2.4.6, the digits example ran 948
updates, 12 validation passes and one held-out evaluation in each mode.
Timing included fit and held-out evaluation, with no intentional waits.
One warm-up was followed by five interleaved trials per mode. Rich wrote
to an in-memory terminal and the panel published to a temporary directory.
The baseline used `print_every=1` to request validation each epoch and
called `evaluate` once after fit. The measurements exclude VS Code painting.

| Mode | Median | Relative to baseline |
| --- | ---: | ---: |
| Standard trainer | 0.244 s | 1.00× |
| Interactive terminal | 0.457 s | 1.87× |
| Terminal with panel publisher | 0.505 s | 2.07× |

The earlier matched run measured 2.19× and 2.29× respectively. Host speed
varied between runs, so compare ratios within each run. The optimized path
builds one immutable snapshot per update, compacts scalar history in one
pass and avoids redundant final chart rendering. Per-step finite-value
checks and history still cost time on small batches. The benchmark checked
exact equality of batch losses, validation losses, epoch training accuracy
and final weights across modes.

### Historical reference before the matched-work benchmark

Windows, Python 3.11.5, NumPy 2.4.6. Each number is median elapsed time around
`model.fit` for three runs after one warm-up per mode. All runs used the
same seeded 948-update digits workload with zero intentional delay. The
terminal wrote to an in-memory interactive stream. The panel benchmark
included publishing frames to a temporary directory. VS Code painting and
human input were outside this benchmark.

| Mode | Before | Current |
| --- | ---: | ---: |
| No callbacks, no epoch validation | 0.277 s | 0.292 s |
| Rich terminal | 0.740 s | 0.547 s |
| Compact terminal and panel publisher | 0.807 s | 0.559 s |

Both monitored modes request validation each epoch and evaluate held-out
data once on completion. The no-callback row is a lower bound for training
alone. The panel workload took about 31% less wall time. Monitoring still has
measurable cost on small networks. Timings vary by host and terminal.
The example now checks display eligibility every five steps, refreshes up
to four times per second and samples layer and parameter details every 50
updates plus the first and final planned steps. It keeps per-step numerical
checks, loss history and scheduled inspections. Library profile defaults
remain configurable. Tensor summaries reuse the computed variance for RMS,
and small history buckets avoid unnecessary sorting.

To measure your system, run the example with `--delay 0` and compare
the timing breakdown over several runs. For a separate seeded synthetic
benchmark with interleaved profiles and traced memory use
`python -m examples.benchmark_monitoring`. That benchmark uses a text sink.

## Current integration limits and development

- The panel follows the latest frame in the linked terminal's temporary
  directory. Use one training process per linked terminal. Reopening the
  panel creates a new terminal. Closing the panel removes its folder and
  normal terminal output resumes on a subsequent refresh.
- The panel keeps up to 1,000 epoch entries and 24 inspected updates.
  Chart history is bounded. The complete scalar history is available on
  the object returned by `fit`. The panel has no replay of earlier runs.
- The panel uses 16 activation bins by default when detailed observations
  are enabled. Very narrow ranges may collapse to one bin. The display can
  show all probabilities through 100 classes and otherwise shows the top five.
- `image_shape=(8, 8)` opts into including the first inspected input in the
  local frame. Use normalized grayscale values and matching dimensions up to
  128 per side. The digits example opts in. Other models omit the image by default.
- The extension reads JSON frames and updates the local webview. It requires
  a shared filesystem between Python and the extension host. No browser,
  external server or marketplace installation is required.

Run `python -m pytest -q` from the project root. To package changes from
the `vscode` directory with Node.js installed, run
`npx @vscode/vsce package --no-dependencies`.
Install the resulting VSIX and reload the editor. Check the four tabs,
layer selection, chart scale, pause banner, next-step navigation and final
metrics with the digits example. A small delay makes manual checks easier.
