import json
import time
from uuid import uuid4
from pathlib import Path

import numpy as np

from vanillanets._fused import _FusedSoftmaxCrossEntropy
from vanillanets.activations import Linear, LeakyReLU, ReLU, Sigmoid, Softmax, Tanh
from vanillanets.callbacks import History, TrainingContext, _PrintCallback
from vanillanets.layers import DenseLayer
from vanillanets.losses import (
    BinaryCrossEntropy,
    CategoricalCrossEntropy,
    MeanSquaredError,
)
from vanillanets.metrics import Accuracy, F1Score, MAE, Precision, R2Score, Recall, RMSE
from vanillanets.optimizers import Adam, SGD


class Model:
    """Sequential neural network model.

    Parameters
    ----------
    seed : int or None, optional
        Seeds **data shuffling only** for ``fit(..., shuffle=True)``. Does not
        reseed weights of layers already added; pass ``seed=`` to
        :class:`DenseLayer` for reproducible weight initialization.
    """

    def __init__(self, seed=None):
        # Create a list of network objects
        self.layers = []
        self.loss = None
        self.optimizer = None
        # Catch-all object for the fast Softmax+CrossEntropy backward pass
        self.softmax_classifier_output = None
        self.metrics = {}
        self.seed = seed
        self.epoch = 0
        self.step = 0
        self._shuffle_rng = np.random.default_rng(seed)

    # Add objects to the model
    def add(self, layer):
        self.layers.append(layer)

    @staticmethod
    def _validate_scalar_metric(name, metric):
        if not getattr(metric, "returns_scalar", True):
            raise ValueError(
                f"Metric {name!r} does not return a scalar (returns_scalar=False) "
                "and cannot be used in Model.set(); run it with direct "
                ".calculate() or after evaluate()."
            )

    # Set loss, optimizer and metrics
    def set(self, *, loss, optimizer, metrics=None, reset_optimizer=False):
        """
        loss: a loss instance (CategoricalCrossEntropy, BinaryCrossEntropy, MeanSquaredError)
        optimizer: an optimizer instance
        metrics: dict of {name: metric_object} or list of metric objects.
                 Each metric object must implement .calculate(predictions, y) and return a scalar.
                 Examples: Accuracy(), Precision(), Recall(), F1Score(),
                           R2Score(), MAE(), RMSE()
        reset_optimizer: when True, call optimizer.reset() to clear its state.
        """
        new_metrics = {}

        if metrics is not None:
            if isinstance(metrics, dict):
                for name, metric in metrics.items():
                    self._validate_scalar_metric(name, metric)
                    new_metrics[name] = metric
            else:
                for metric in metrics:
                    name = type(metric).__name__.lower()
                    if name in new_metrics:
                        raise ValueError(
                            f"Duplicate metric name {name!r} in metrics list; "
                            "pass a dict with distinct names instead."
                        )
                    self._validate_scalar_metric(name, metric)
                    new_metrics[name] = metric

        self.loss = loss
        self.optimizer = optimizer
        self.metrics = new_metrics

        if reset_optimizer and self.optimizer is not None:
            self.optimizer.reset()

        self.finalize()

    # Finalize the model setup
    def finalize(self):
        # If the last layer is Softmax and the loss is Categorical Cross-Entropy,
        # we create the combined object for a much faster backward pass.
        if not self.layers or self.loss is None:
            self.softmax_classifier_output = None
            return

        if isinstance(self.layers[-1], Softmax) and isinstance(
            self.loss, CategoricalCrossEntropy
        ):
            self.softmax_classifier_output = _FusedSoftmaxCrossEntropy()
        else:
            self.softmax_classifier_output = None

    # Run a forward pass through all layers and return final output
    def predict(self, X):
        layer_input = X
        for layer in self.layers:
            layer.forward(layer_input)
            layer_input = layer.output
        return layer_input

    def per_sample_loss(self, X, y):
        """Return one scalar loss per sample without changing loss semantics.

        Binary cross-entropy intentionally exposes its raw ``(n, k)`` losses;
        this convenience method is the boundary at which those are averaged
        across output columns.
        """
        sample_losses = self.loss.forward(self.predict(X), y)
        if sample_losses.ndim > 1:
            return np.mean(sample_losses, axis=-1)
        return sample_losses.copy()

    @staticmethod
    def _copy_probe_value(value):
        return None if value is None else np.array(value, copy=True)

    def trace(self, X, y):
        """Inspect a forward/backward probe without changing layer caches.

        The returned arrays belong to the probe.  In particular, a subsequent
        validation pass cannot overwrite the data exposed by this result.
        Optimizer state and parameters are never changed.
        """
        if self.loss is None or self.optimizer is None:
            raise ValueError("Configure loss and optimizer with Model.set() before trace().")

        attrs = ("inputs", "output", "dinputs", "dweights", "dbiases")
        missing = object()
        cache_snapshot = [
            {attr: getattr(layer, attr, missing) for attr in attrs}
            for layer in self.layers
        ]
        previous_loss_dinputs = getattr(self.loss, "dinputs", missing)
        previous_fused_dinputs = (
            getattr(self.softmax_classifier_output, "dinputs", missing)
            if self.softmax_classifier_output is not None
            else missing
        )

        try:
            output = self.predict(X)
            raw_sample_losses = self.loss.forward(output, y)
            sample_losses = (
                np.mean(raw_sample_losses, axis=-1)
                if raw_sample_losses.ndim > 1
                else raw_sample_losses
            )

            fused_index = len(self.layers) - 1 if self.softmax_classifier_output else None
            if self.softmax_classifier_output is not None:
                self.softmax_classifier_output.backward(output, y)
                grad_output = self.softmax_classifier_output.dinputs
                layers_to_backprop = self.layers[:-1]
            else:
                self.loss.backward(output, y)
                grad_output = self.loss.dinputs
                layers_to_backprop = self.layers

            for layer in reversed(layers_to_backprop):
                layer.backward(grad_output)
                grad_output = layer.dinputs

            layer_records = []
            update_preview = []
            for index, layer in enumerate(self.layers):
                is_fused = index == fused_index
                layer_records.append(
                    {
                        "index": index,
                        "layer": type(layer).__name__,
                        "inputs": self._copy_probe_value(getattr(layer, "inputs", None)),
                        "output": self._copy_probe_value(getattr(layer, "output", None)),
                        "dweights": None
                        if is_fused
                        else self._copy_probe_value(getattr(layer, "dweights", None)),
                        "dbiases": None
                        if is_fused
                        else self._copy_probe_value(getattr(layer, "dbiases", None)),
                        "fused": is_fused,
                    }
                )
                if hasattr(layer, "weights"):
                    preview = self.optimizer.preview_update(layer)
                    update_preview.append(
                        {
                            "index": index,
                            "layer": type(layer).__name__,
                            "weight_delta": np.array(preview["weight_delta"], copy=True),
                            "bias_delta": np.array(preview["bias_delta"], copy=True),
                        }
                    )

            return {
                "loss": float(np.mean(sample_losses)),
                "per_sample_loss": np.array(sample_losses, copy=True),
                "layers": layer_records,
                "optimizer_update": update_preview,
            }
        finally:
            for layer, saved in zip(self.layers, cache_snapshot):
                for attr, value in saved.items():
                    if value is missing:
                        if hasattr(layer, attr):
                            delattr(layer, attr)
                    else:
                        setattr(layer, attr, value)
            if previous_loss_dinputs is missing:
                if hasattr(self.loss, "dinputs"):
                    delattr(self.loss, "dinputs")
            else:
                self.loss.dinputs = previous_loss_dinputs
            if self.softmax_classifier_output is not None:
                if previous_fused_dinputs is missing:
                    if hasattr(self.softmax_classifier_output, "dinputs"):
                        delattr(self.softmax_classifier_output, "dinputs")
                else:
                    self.softmax_classifier_output.dinputs = previous_fused_dinputs

    def snapshot(self):
        """Copy each trainable layer's weights and biases.

        Layer attributes themselves are live arrays; use this method when a
        stable checkpoint is required.
        """
        return [
            {"weights": layer.weights.copy(), "biases": layer.biases.copy()}
            for layer in self.layers
            if hasattr(layer, "weights")
        ]

    def summary(self):
        """Return a compact textual description of the sequential architecture."""
        lines = ["VanillaNets Model"]
        total_parameters = 0
        for index, layer in enumerate(self.layers):
            if hasattr(layer, "weights"):
                parameters = int(layer.weights.size + layer.biases.size)
                total_parameters += parameters
                shape = f"{layer.weights.shape[0]} -> {layer.weights.shape[1]}"
                lines.append(f"{index}: {type(layer).__name__} ({shape}), params={parameters}")
            else:
                lines.append(f"{index}: {type(layer).__name__}")
        lines.append(f"Total parameters: {total_parameters}")
        return "\n".join(lines)

    def _architecture(self):
        if self.loss is None or self.optimizer is None:
            raise ValueError("Configure loss and optimizer with Model.set() before save().")
        layers = []
        for layer in self.layers:
            if isinstance(layer, DenseLayer):
                layers.append(
                    {
                        "type": "DenseLayer",
                        "n_inputs": int(layer.weights.shape[0]),
                        "n_neurons": int(layer.weights.shape[1]),
                    }
                )
            else:
                layers.append({"type": type(layer).__name__})
        optimizer_config = {
            "type": type(self.optimizer).__name__,
            "learning_rate": self.optimizer.learning_rate,
            "decay": self.optimizer.decay,
        }
        if isinstance(self.optimizer, SGD):
            optimizer_config["momentum"] = self.optimizer.momentum
        elif isinstance(self.optimizer, Adam):
            optimizer_config.update(
                {
                    "epsilon": self.optimizer.epsilon,
                    "beta_1": self.optimizer.beta_1,
                    "beta_2": self.optimizer.beta_2,
                }
            )
        else:
            raise ValueError("Only SGD and Adam can be serialized.")
        return {
            "format": 1,
            "seed": self.seed,
            "layers": layers,
            "loss": type(self.loss).__name__,
            "optimizer": optimizer_config,
            "metrics": {name: type(metric).__name__ for name, metric in self.metrics.items()},
        }

    def save(self, path):
        """Save JSON architecture and NPZ weights; optimizer state is not saved."""
        archive_path = Path(path)
        if archive_path.suffix != ".npz":
            archive_path = archive_path.with_suffix(".npz")
        arrays = {"architecture": json.dumps(self._architecture())}
        for index, layer in enumerate(self.layers):
            if hasattr(layer, "weights"):
                arrays[f"layer_{index}_weights"] = layer.weights
                arrays[f"layer_{index}_biases"] = layer.biases
        np.savez(archive_path, **arrays)

    @classmethod
    def load(cls, path):
        """Load an NPZ model archive with fresh (empty) optimizer state."""
        archive_path = Path(path)
        if archive_path.suffix != ".npz":
            archive_path = archive_path.with_suffix(".npz")
        activation_types = {
            "Linear": Linear,
            "ReLU": ReLU,
            "LeakyReLU": LeakyReLU,
            "Sigmoid": Sigmoid,
            "Tanh": Tanh,
            "Softmax": Softmax,
        }
        loss_types = {
            "BinaryCrossEntropy": BinaryCrossEntropy,
            "CategoricalCrossEntropy": CategoricalCrossEntropy,
            "MeanSquaredError": MeanSquaredError,
        }
        metric_types = {
            "Accuracy": Accuracy,
            "Precision": Precision,
            "Recall": Recall,
            "F1Score": F1Score,
            "R2Score": R2Score,
            "MAE": MAE,
            "RMSE": RMSE,
        }
        with np.load(archive_path, allow_pickle=False) as data:
            architecture = json.loads(str(data["architecture"].item()))
            if architecture.get("format") != 1:
                raise ValueError("Unsupported VanillaNets model archive format.")
            model = cls(seed=architecture.get("seed"))
            for index, layer_config in enumerate(architecture["layers"]):
                layer_type = layer_config["type"]
                if layer_type == "DenseLayer":
                    layer = DenseLayer(
                        layer_config["n_inputs"], layer_config["n_neurons"], init="xavier"
                    )
                    layer.weights = data[f"layer_{index}_weights"].copy()
                    layer.biases = data[f"layer_{index}_biases"].copy()
                elif layer_type in activation_types:
                    layer = activation_types[layer_type]()
                else:
                    raise ValueError(f"Unsupported layer type in archive: {layer_type!r}")
                model.add(layer)
            optimizer_config = dict(architecture["optimizer"])
            optimizer_type = optimizer_config.pop("type")
            if optimizer_type == "SGD":
                optimizer = SGD(**optimizer_config)
            elif optimizer_type == "Adam":
                optimizer = Adam(**optimizer_config)
            else:
                raise ValueError(f"Unsupported optimizer type in archive: {optimizer_type!r}")
            loss_type = architecture["loss"]
            if loss_type not in loss_types:
                raise ValueError(f"Unsupported loss type in archive: {loss_type!r}")
            metrics = {}
            for name, metric_type in architecture.get("metrics", {}).items():
                if metric_type not in metric_types:
                    raise ValueError(f"Unsupported metric type in archive: {metric_type!r}")
                metrics[name] = metric_types[metric_type]()
            model.set(loss=loss_types[loss_type](), optimizer=optimizer, metrics=metrics)
        return model

    # Compute loss and all configured metrics for a given dataset
    # without performing any backward pass / parameter updates
    def evaluate(self, X, y):
        predictions = self.predict(X)
        loss_value = self.loss.calculate(predictions, y)

        results = {}
        for name, metric in self.metrics.items():
            results[name] = metric.calculate(predictions, y)

        return loss_value, results

    def _run_step(self, X_batch, y_batch, ctx=None, step_callbacks=(), update_callbacks=()):
        clock = time.perf_counter
        timed = bool(step_callbacks) and any(
            getattr(cb, "needs_stage_timing", False) for cb in step_callbacks
        )
        if step_callbacks:
            ctx.run_step += 1
            ctx.stage = "forward_begin"
            ctx.timing = {}
            for cb in step_callbacks:
                hook = getattr(cb, "on_forward_begin", None)
                if hook is not None:
                    hook(ctx)
        if timed:
            started = clock()
        # --- FORWARD PASS ---
        layer_input = X_batch
        for layer in self.layers:
            layer.forward(layer_input)
            layer_input = layer.output

        if step_callbacks:
            if timed:
                ctx.timing["forward_seconds"] = clock() - started
            ctx.logs["output"] = layer_input
            ctx.stage = "forward_end"
            for cb in step_callbacks:
                cb.on_forward_end(ctx)

        # --- LOSS & METRICS (computed before parameter update) ---
        if step_callbacks:
            ctx.stage = "loss"
        step_loss = float(self.loss.calculate(layer_input, y_batch))
        step_metrics = {
            name: float(metric.calculate(layer_input, y_batch))
            for name, metric in self.metrics.items()
        }

        if step_callbacks:
            ctx.logs["loss"] = step_loss
            ctx.logs.update(step_metrics)
            ctx.stage = "loss_end"
            for cb in step_callbacks:
                cb.on_loss_end(ctx)

        # --- BACKWARD PASS ---
        if step_callbacks:
            ctx.stage = "backward"
        if timed:
            started = clock()
        if self.softmax_classifier_output is not None:
            self.softmax_classifier_output.backward(layer_input, y_batch)
            dinputs = self.softmax_classifier_output.dinputs
            layers_to_backprop = self.layers[:-1]
        else:
            self.loss.backward(layer_input, y_batch)
            dinputs = self.loss.dinputs
            layers_to_backprop = self.layers

        for layer in reversed(layers_to_backprop):
            layer.backward(dinputs)
            dinputs = layer.dinputs

        if step_callbacks:
            if timed:
                ctx.timing["backward_seconds"] = clock() - started
            ctx.stage = "backward_end"
            for cb in step_callbacks:
                cb.on_backward_end(ctx)

        # --- OPTIMIZATION ---
        self.optimizer.update_learning_rate()
        if step_callbacks:
            ctx.stage = "update_begin"
            for cb in update_callbacks:
                hook = getattr(cb, "on_update_begin", None)
                if hook is not None:
                    hook(ctx)
        if timed:
            started = clock()
        for layer in self.layers:
            if hasattr(layer, "weights"):
                self.optimizer.update_params(layer)
        self.optimizer.advance_step()

        lr = float(self.optimizer.current_learning_rate)
        if step_callbacks:
            ctx.completed_steps += 1
            if timed:
                ctx.timing["update_seconds"] = clock() - started
            ctx.logs["lr"] = lr
            ctx.stage = "update_end"
            for cb in step_callbacks:
                cb.on_update_end(ctx)

        return step_loss, step_metrics, lr

    def train_step(self, X_batch, y_batch):
        """Run one forward, loss, metrics, backward, and optimizer update step.

        Increments ``self.step`` by 1 and returns unweighted step stats
        (``loss``, ``metrics``, ``lr``). Metrics are computed before the
        parameter update.
        """
        self.step += 1
        step_loss, step_metrics, lr = self._run_step(X_batch, y_batch)
        return {"loss": step_loss, "metrics": step_metrics, "lr": lr}

    # Train the model
    def fit(
        self,
        X,
        y,
        *,
        epochs=1,
        batch_size=None,
        shuffle=False,
        seed=None,
        print_every=100,
        validation_data=None,
        callbacks=None,
        monitor=False,
    ):
        """Train the model and return a :class:`History` object.

        Parameters
        ----------
        batch_size : int or None, optional
            Mini-batch size. ``None`` runs full-batch updates.
        shuffle : bool, optional
            Whether to shuffle sample order at the start of each epoch.
        seed : int or None, optional
            Seeds **shuffling only** for this ``fit`` call (does not reseed
            layer weights). When ``None``, reuses the RNG from ``Model(seed=)``.
        print_every : int or None, optional
            Print status every ``print_every`` global epochs (``0``/``None``
            disables printing). Printed training metrics are computed **before**
            the parameter update.
        validation_data : tuple (X_val, y_val) or None, optional
            Validation runs on print epochs unless a callback sets
            ``needs_validation = True``, which requests validation every epoch.
        callbacks : sequence of Callback or None, optional
            Lifecycle callbacks invoked during training.
        monitor : bool, str or LiveMonitor, optional
            True loads the configured live monitor. A profile name overrides
            the configured profile. Pass a LiveMonitor for
            custom settings. The live display replaces periodic printing.

        Epoch loss and metrics are sample-weighted across steps. A custom loss
        with ``reduction = "sum"`` is divided by the number of samples across
        the epoch. Step logs retain the loss returned by the loss function.
        """
        n_samples = len(X)
        if n_samples == 0:
            raise ValueError("X and y must be non-empty")
        if batch_size is not None:
            if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
                raise ValueError("batch_size must be a positive integer or None")

        effective_batch_size = n_samples if batch_size is None else batch_size
        is_full_batch = effective_batch_size >= n_samples and not shuffle

        X_data = X if is_full_batch else np.asarray(X)
        y_data = y if is_full_batch else np.asarray(y)
        shuffle_rng = np.random.default_rng(seed) if seed is not None else self._shuffle_rng

        user_callbacks = list(callbacks or ())
        if monitor is not False:
            from .monitoring import LiveMonitor

            if any(isinstance(cb, LiveMonitor) for cb in user_callbacks):
                raise ValueError("Use monitor or a LiveMonitor callback, not both")
            if monitor is True:
                monitor = LiveMonitor.from_config()
            elif isinstance(monitor, str):
                from .monitoring.config import PROFILE_OVERRIDES

                if monitor in PROFILE_OVERRIDES:
                    monitor = LiveMonitor.from_config(profile=monitor)
            if not isinstance(monitor, LiveMonitor):
                raise TypeError("monitor must be a bool, a known profile name or a LiveMonitor")
            user_callbacks.append(monitor)
            print_every = 0
        any_needs_validation = any(
            getattr(cb, "needs_validation", False) for cb in user_callbacks
        )
        validation_intervals = tuple(
            interval
            for cb in user_callbacks
            if (interval := getattr(cb, "validation_every", 0))
        )
        all_callbacks = list(user_callbacks)
        if print_every is not None and print_every > 0:
            all_callbacks.append(_PrintCallback(print_every))
        observers = [cb for cb in user_callbacks if getattr(cb, "observes_training", False)]
        other_callbacks = [cb for cb in user_callbacks if not getattr(cb, "observes_training", False)]
        step_callbacks = observers + other_callbacks
        update_callbacks = other_callbacks + observers
        sum_loss = getattr(self.loss, "reduction", None) == "sum"

        config = {
            "epochs": int(epochs),
            "batch_size": None if batch_size is None else int(batch_size),
            "shuffle": bool(shuffle),
            "seed": seed if seed is not None else self.seed,
            "print_every": print_every,
            "n_samples": int(n_samples),
            "optimizer": type(self.optimizer).__name__,
            "loss": type(self.loss).__name__,
            "metrics": list(self.metrics.keys()),
            "has_validation": validation_data is not None,
        }
        history = History(metric_names=list(self.metrics.keys()), config=config)
        ctx = TrainingContext(
            model=self,
            epoch=self.epoch,
            step=self.step,
            total_epochs=self.epoch + int(epochs),
            total_steps=int(
                epochs * np.ceil(n_samples / effective_batch_size)
            ),
            run_id=uuid4().hex,
            stage="train_begin",
        )

        metric_names = tuple(self.metrics.keys())
        t0 = time.perf_counter()

        started_callbacks = []
        training_error = None
        try:
            for cb in sorted(all_callbacks, key=lambda item: not getattr(item, "observes_training", False)):
                started_callbacks.append(cb)
                cb.on_train_begin(ctx)
            if not ctx.stop_training:
                for _ in range(epochs):
                    self.epoch += 1
                    ctx.epoch = self.epoch
                    ctx.batch = None
                    ctx.batch_index = 0
                    ctx.batches_per_epoch = int(
                        np.ceil(n_samples / effective_batch_size)
                    )
                    ctx.logs = {}
                    ctx.stage = "epoch_begin"

                    for cb in all_callbacks:
                        cb.on_epoch_begin(ctx)
                    if ctx.stop_training:
                        break

                    if shuffle:
                        perm = shuffle_rng.permutation(n_samples)
                        X_epoch = X_data[perm]
                        y_epoch = y_data[perm]
                    else:
                        X_epoch = X_data
                        y_epoch = y_data

                    stopped_in_step = False
                    last_lr = float(self.optimizer.current_learning_rate)

                    if is_full_batch:
                        self.step += 1
                        if step_callbacks:
                            ctx.step = self.step
                            ctx.batch = (X_epoch, y_epoch)
                            ctx.batch_index = 1
                            ctx.logs = {}
                            ctx.stage = "forward"

                        step_loss, step_metrics, last_lr = self._run_step(
                            X_epoch, y_epoch, ctx=ctx, step_callbacks=step_callbacks,
                            update_callbacks=update_callbacks,
                        )
                        history.record_step(self.step, step_loss, step_metrics, last_lr)
                        epoch_loss = step_loss / n_samples if sum_loss else step_loss
                        epoch_metrics = step_metrics
                        stopped_in_step = ctx.stop_training if step_callbacks else False
                    else:
                        total_samples = 0
                        loss_sum = 0.0
                        metric_sums = {name: 0.0 for name in metric_names}
                        for batch_index, start in enumerate(
                            range(0, n_samples, effective_batch_size), start=1
                        ):
                            end = min(start + effective_batch_size, n_samples)
                            X_batch = X_epoch[start:end]
                            y_batch = y_epoch[start:end]
                            batch_len = end - start

                            self.step += 1
                            if step_callbacks:
                                ctx.step = self.step
                                ctx.batch = (X_batch, y_batch)
                                ctx.batch_index = batch_index
                                ctx.logs = {}
                                ctx.stage = "forward"

                            step_loss, step_metrics, last_lr = self._run_step(
                                X_batch, y_batch, ctx=ctx, step_callbacks=step_callbacks,
                                update_callbacks=update_callbacks,
                            )
                            history.record_step(
                                self.step, step_loss, step_metrics, last_lr
                            )
                            total_samples += batch_len
                            loss_sum += step_loss if sum_loss else step_loss * batch_len
                            for name in metric_names:
                                metric_sums[name] += step_metrics[name] * batch_len

                            if step_callbacks and ctx.stop_training:
                                stopped_in_step = True
                                break

                        epoch_loss = loss_sum / total_samples
                        epoch_metrics = {
                            name: metric_sums[name] / total_samples for name in metric_names
                        }

                    # Run validation after backward/update so it doesn't clobber
                    # cached layer state needed during backpropagation.
                    val_loss = None
                    val_metric_results = None
                    is_print_epoch = (
                        print_every is not None
                        and print_every > 0
                        and self.epoch % print_every == 0
                    )
                    is_validation_epoch = any(
                        (ctx.completed_epochs + 1) % interval == 0
                        for interval in validation_intervals
                    )
                    if validation_data is not None and (
                        any_needs_validation or is_print_epoch or is_validation_epoch
                    ):
                        ctx.stage = "validating"
                        X_val, y_val = validation_data
                        raw_val_loss, raw_val_metrics = self.evaluate(X_val, y_val)
                        val_loss = float(raw_val_loss) / len(X_val) if sum_loss else float(raw_val_loss)
                        val_metric_results = {
                            name: float(val) for name, val in raw_val_metrics.items()
                        }

                    ctx.batch = None
                    ctx.logs = {"loss": epoch_loss, "lr": last_lr, **epoch_metrics}
                    if val_loss is not None:
                        ctx.logs["val_loss"] = val_loss
                        for name, val in val_metric_results.items():
                            ctx.logs[f"val_{name}"] = val

                    history.record_epoch(
                        self.epoch,
                        epoch_loss,
                        epoch_metrics,
                        last_lr,
                        val_loss=val_loss,
                        val_metrics=val_metric_results,
                    )
                    ctx.stage = "epoch_end"
                    if ctx.batch_index == ctx.batches_per_epoch or not step_callbacks:
                        ctx.completed_epochs += 1

                    for cb in all_callbacks:
                        cb.on_epoch_end(ctx)

                    if stopped_in_step or ctx.stop_training:
                        break
            ctx.status = "stopped" if ctx.stop_training else "completed"
        except BaseException as error:
            training_error = error
            ctx.status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            raise
        finally:
            history.elapsed_seconds = time.perf_counter() - t0
            ctx.last_stage = ctx.stage
            ctx.stage = "train_end"
            cleanup_error = None
            for cb in sorted(started_callbacks, key=lambda item: getattr(item, "observes_training", False)):
                try:
                    cb.on_train_end(ctx)
                except BaseException as error:
                    if cleanup_error is None:
                        cleanup_error = error
                    if training_error is None:
                        ctx.status = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            if training_error is None and cleanup_error is not None:
                raise cleanup_error

        return history
