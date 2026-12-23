# VanillaNets 1.4.0

Follow training in your IDE with `model.fit(X, y, monitor=True)`. Inspect
predictions, loss, gradients and actual weight changes on selected steps.
The terminal, notebook and optional VS Code panel use the same observations.

## Install

    python -m pip install --upgrade "vanillanets[monitor]==1.4.0"

For the core install, omit `[monitor]`. Rich is optional. For VS Code,
install the attached `vanillanets-monitor.vsix` via **Extensions: Install
from VSIX…** and run **VanillaNets: Open Training Monitor**.

## Monitoring

* Use `monitor="efficient"` for small, fast batches. It samples layers
  and updates every 50 steps plus the first and final planned steps.
  Brief changes between samples may be missed. Per-step scalar metrics
  and non-finite checks remain active.
* Pass `LiveMonitor(inspect_steps=(2, 80))` to pause on selected updates.
  Timing separates monitoring, training, deliberate delays and pauses.
* See the [monitoring guide](https://github.com/UmarBalak/vanillanet-library/blob/v1.4.0/docs/monitoring.md)
  for configuration, local data handling, benchmarks and limitations.

## Upgrading from PyPI 1.0.1

This release also includes mini-batch training, callbacks, History,
model inspection, persistence, plotting and configurable terminal views.
Review the [lifecycle guide](https://github.com/UmarBalak/vanillanet-library/blob/v1.4.0/docs/lifecycle.md)
before upgrading custom training code. The legacy `activation=` constructor
argument and old optimizer hooks were removed. Add activation layers
explicitly, for example `model.add(ReLU())` after a dense layer.
