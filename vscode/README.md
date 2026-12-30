# VanillaNets Monitor

See how a training batch changes your model, directly beside your Python code.
Compare training and validation curves, then inspect the gradient and the
actual change in a selected weight.

## Start a run

1. Open the Command Palette and run **VanillaNets: Open Training Monitor**.
2. Activate your Python environment in the new **VanillaNets** terminal.
3. Install the [VanillaNets Python package](https://pypi.org/project/vanillanets/) in that environment.

   ```sh
   python -m pip install "vanillanets[monitor]>=1.4.0"
   ```

4. Enable monitoring in your training script and run it in the same terminal.

   ```python
   model.fit(X_train, y_train, epochs=12, batch_size=16,
             validation_data=(X_val, y_val), monitor=True)
   ```

## Inspect a weight update

With VanillaNets 1.5.0, use `monitor="learning"` for a focused Overview.
Choose **Inspect update** to see the latest captured prediction, loss and
weight change. Expand **How this weight changed** for the first example's
contribution to the dense gradient and the optimizer arithmetic. Select a
ReLU layer in Network to check the fraction of outputs that were zero.
Use `monitor="interactive"` to keep the full set of charts in Overview.

The panel captures the first step automatically. To pause at specific updates,
pass a monitor instance in your fit call.

```python
from vanillanets import LiveMonitor

model.fit(X_train, y_train, epochs=12, batch_size=16,
          monitor=LiveMonitor(inspect_steps=(2, 80)))
```

| View | What you can check |
| --- | --- |
| Overview | Compare loss and metrics by step or epoch. |
| Network | Select a layer to see its output shape, activations and gradient magnitudes. |
| Inspector | Follow a recorded prediction through loss, batch gradient and optimizer update. |
| Diagnostics | Review repeated findings, thresholds and suggested checks. |

## Installation and local data

Requires VS Code 1.85 or later. If you installed the earlier GitHub VSIX
(`vanillanets.vanillanets-monitor`), uninstall it before installing this
edition. Both register the same command under different extension IDs.

The linked terminal and panel exchange snapshots through a temporary directory.
Python and the extension host must share a filesystem. Use one run per linked
terminal. Closing the panel removes its directory. Inspected examples may
include an input image when your script sets `image_shape`.

[Monitoring guide](https://github.com/UmarBalak/vanillanets/blob/main/docs/monitoring.md) · [Report an issue](https://github.com/UmarBalak/vanillanets/issues)
