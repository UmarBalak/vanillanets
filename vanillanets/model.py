import time
import warnings

import numpy as np

from vanillanets._fused import _FusedSoftmaxCrossEntropy
from vanillanets.activations import Softmax
from vanillanets.callbacks import History, TrainingContext, _PrintCallback
from vanillanets.losses import CategoricalCrossEntropy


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
    def set(self, *, loss, optimizer, accuracy=None, metrics=None, reset_optimizer=False):
        """
        loss: a loss instance (CategoricalCrossEntropy, BinaryCrossEntropy, MeanSquaredError)
        optimizer: an optimizer instance
        accuracy: (deprecated) single metric object with a .calculate(predictions, y) method.
                  Automatically folded into `metrics` under 'accuracy' when that name is free.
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

        if accuracy is not None:
            if "accuracy" in new_metrics:
                raise ValueError(
                    "Cannot pass both 'accuracy' and a metric named 'accuracy' in "
                    "'metrics'; use 'metrics' alone."
                )
            self._validate_scalar_metric("accuracy", accuracy)
            warnings.warn(
                "Model.set(accuracy=...) is deprecated and will be removed in v1.2.0; "
                "pass metrics={'accuracy': ...} or metrics=[Accuracy()] instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            new_metrics["accuracy"] = accuracy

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

    # Compute loss and all configured metrics for a given dataset
    # without performing any backward pass / parameter updates
    def evaluate(self, X, y):
        predictions = self.predict(X)
        loss_value = self.loss.calculate(predictions, y)

        results = {}
        for name, metric in self.metrics.items():
            results[name] = metric.calculate(predictions, y)

        return loss_value, results

    def _run_step(self, X_batch, y_batch, ctx=None, step_callbacks=()):
        # --- FORWARD PASS ---
        layer_input = X_batch
        for layer in self.layers:
            layer.forward(layer_input)
            layer_input = layer.output

        if step_callbacks:
            ctx.logs["output"] = layer_input
            for cb in step_callbacks:
                cb.on_forward_end(ctx)

        # --- LOSS & METRICS (computed before parameter update) ---
        step_loss = float(self.loss.calculate(layer_input, y_batch))
        step_metrics = {
            name: float(metric.calculate(layer_input, y_batch))
            for name, metric in self.metrics.items()
        }

        if step_callbacks:
            ctx.logs["loss"] = step_loss
            ctx.logs.update(step_metrics)
            for cb in step_callbacks:
                cb.on_loss_end(ctx)

        # --- BACKWARD PASS ---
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
            for cb in step_callbacks:
                cb.on_backward_end(ctx)

        # --- OPTIMIZATION ---
        self.optimizer.update_learning_rate()
        for layer in self.layers:
            if hasattr(layer, "weights"):
                self.optimizer.update_params(layer)
        self.optimizer.advance_step()

        lr = float(self.optimizer.current_learning_rate)
        if step_callbacks:
            ctx.logs["lr"] = lr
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

        Epoch loss and metrics are sample-weighted across steps so a partial
        final batch contributes proportionally to its row count. Step logs in
        ``History`` stay unweighted means for each step.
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
        any_needs_validation = any(
            getattr(cb, "needs_validation", False) for cb in user_callbacks
        )
        all_callbacks = list(user_callbacks)
        if print_every is not None and print_every > 0:
            all_callbacks.append(_PrintCallback(print_every))
        step_callbacks = [cb for cb in all_callbacks if type(cb) is not _PrintCallback]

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
        ctx = TrainingContext(model=self, epoch=self.epoch, step=self.step)

        metric_names = tuple(self.metrics.keys())
        t0 = time.perf_counter()

        for cb in all_callbacks:
            cb.on_train_begin(ctx)

        try:
            if not ctx.stop_training:
                for _ in range(epochs):
                    self.epoch += 1
                    ctx.epoch = self.epoch
                    ctx.batch = None
                    ctx.logs = {}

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
                            ctx.logs = {}

                        step_loss, step_metrics, last_lr = self._run_step(
                            X_epoch, y_epoch, ctx=ctx, step_callbacks=step_callbacks
                        )
                        history.record_step(self.step, step_loss, step_metrics, last_lr)
                        epoch_loss = step_loss
                        epoch_metrics = step_metrics
                        stopped_in_step = ctx.stop_training if step_callbacks else False
                    else:
                        total_samples = 0
                        loss_sum = 0.0
                        metric_sums = {name: 0.0 for name in metric_names}
                        for start in range(0, n_samples, effective_batch_size):
                            end = min(start + effective_batch_size, n_samples)
                            X_batch = X_epoch[start:end]
                            y_batch = y_epoch[start:end]
                            batch_len = end - start

                            self.step += 1
                            if step_callbacks:
                                ctx.step = self.step
                                ctx.batch = (X_batch, y_batch)
                                ctx.logs = {}

                            step_loss, step_metrics, last_lr = self._run_step(
                                X_batch, y_batch, ctx=ctx, step_callbacks=step_callbacks
                            )
                            history.record_step(
                                self.step, step_loss, step_metrics, last_lr
                            )
                            total_samples += batch_len
                            loss_sum += step_loss * batch_len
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
                    if validation_data is not None and (any_needs_validation or is_print_epoch):
                        X_val, y_val = validation_data
                        raw_val_loss, raw_val_metrics = self.evaluate(X_val, y_val)
                        val_loss = float(raw_val_loss)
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

                    for cb in all_callbacks:
                        cb.on_epoch_end(ctx)

                    if stopped_in_step or ctx.stop_training:
                        break
        finally:
            history.elapsed_seconds = time.perf_counter() - t0
            for cb in all_callbacks:
                cb.on_train_end(ctx)

        return history