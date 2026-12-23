"""Synchronous collection and retention for LiveMonitor."""

import json
import math
import time
from collections import OrderedDict, deque
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, Optional, Tuple
from uuid import uuid4

import numpy as np

from vanillanets.activations import ReLU, Sigmoid, Softmax, Tanh
from vanillanets.losses import BinaryCrossEntropy, CategoricalCrossEntropy, Loss
from vanillanets.metrics import Accuracy, F1Score, MAE, Precision, R2Score, Recall, RMSE

from .config import DiagnosticConfig, ObservationConfig
from .diagnostics import DiagnosticAnalyzer
from .events import json_safe, scalar_logs
from .observations import (
    DiagnosticFinding,
    LayerSnapshot,
    ParameterObservation,
    TrainingSnapshot,
    TrainingSummary,
    tensor_stats,
)


class _DiagnosticInput(NamedTuple):
    """Readings needed before the final immutable snapshot is constructed."""

    global_step: int
    stage: str
    training_metrics: dict
    validation_metrics: dict
    layers: tuple


class ObservationPipeline:
    """Collect one coherent observation across the stages of a training step."""

    def __init__(self, settings=None, diagnostics=None, path=None, **sampling):
        if "history_limit" in sampling:
            sampling["history_size"] = sampling.pop("history_limit")
        self.settings = replace(settings or ObservationConfig(), **sampling)
        self.activation_bins = self.settings.histogram_bins
        self.path = None if path is None else Path(path)
        self._analyzer = DiagnosticAnalyzer(config=diagnostics)
        self._history = deque(maxlen=self.settings.history_size)
        self._findings = OrderedDict()
        self._layers = ()
        self._file = None
        self.summary = None

    @property
    def latest_snapshot(self) -> Optional[TrainingSnapshot]:
        return self._history[-1] if self._history else None

    @property
    def snapshots(self) -> Tuple[TrainingSnapshot, ...]:
        return tuple(self._history)

    @property
    def latest_layers(self) -> Tuple[LayerSnapshot, ...]:
        return self._layers

    @property
    def findings(self) -> Tuple[DiagnosticFinding, ...]:
        return tuple(self._findings.values())

    def start(self, ctx):
        self._history.clear()
        self._findings.clear()
        self._layers = ()
        self._analyzer.reset()
        self._run_id = ctx.run_id or uuid4().hex
        self._base_step = ctx.step
        self._started = time.perf_counter()
        self.monitoring_seconds = 0.0
        self.paused_seconds = 0.0
        self._latest_step = self._latest_epoch = None
        self._best_training, self._best_validation = {}, {}
        self._best_modes = {"loss": "min"}
        for name, metric in getattr(ctx.model, "metrics", {}).items():
            mode = getattr(metric, "monitor_mode", None)
            if mode is None:
                if isinstance(metric, (Accuracy, F1Score, Precision, R2Score, Recall)):
                    mode = "max"
                elif isinstance(metric, (MAE, RMSE)):
                    mode = "min"
            if mode in ("min", "max"):
                self._best_modes[name] = mode
        self._inactive_runs = {}
        self._diagnosed_layer_step = -self.settings.diagnostic_every
        self._pending = []
        self._step_active = False
        self._before = {}
        self._gradients = {}
        self._current = []
        self.summary = None
        self._epoch_started = self._started
        self._samples = 0
        self._file = None if self.path is None else self.path.open("a", encoding="utf-8")
        loss = getattr(ctx.model, "loss", None)
        reduction = getattr(loss, "reduction", None)
        if reduction is None and getattr(type(loss), "calculate", None) is Loss.calculate:
            reduction = "mean"
        self._loss_reduction = reduction

    def epoch_begin(self):
        self._epoch_started = time.perf_counter()

    def _stats(self, array):
        return tensor_stats(array, histogram_bins=self.settings.histogram_bins)

    def forward_begin(self, ctx):
        self._step_started = time.perf_counter()
        self._step_active = True
        self._pending = []
        self._current = []
        self._before = {}
        self._gradients.clear()
        self._input = self._target = self._prediction = self._target_distribution = None
        self._loss_components = None
        self._batch_size = None
        local_step = ctx.run_step or ctx.step - self._base_step
        edge = local_step == 1 or local_step == ctx.total_steps
        self._updates = self.settings.detailed and (edge or local_step % self.settings.update_every == 0)
        self._sampled = self.settings.detailed and (
            edge or self._updates or local_step % self.settings.layer_every == 0
        )
        if ctx.batch is not None:
            inputs, targets = ctx.batch
            self._batch_size = len(inputs)
            if self._sampled:
                self._input, self._target = self._stats(inputs), self._stats(targets)
            self._check("input", inputs, ctx, stats=self._input)
            self._check("target", targets, ctx, stats=self._target)

    @staticmethod
    def _layer_id(index, layer):
        return f"{index}:{type(layer).__name__}"

    def _check(self, scope, value, ctx, *, stats=None, layer_id=None, parameter=None):
        if value is None:
            return
        if scope == "loss":
            count = int(not math.isfinite(value))
        elif stats is not None and stats.finite_fraction is not None:
            count = stats.non_finite_count
        else:
            array = value if type(value) is np.ndarray else np.asarray(value)
            if array.dtype.kind not in "fc":
                return
            finite = np.isfinite(array)
            count = finite.size - int(np.count_nonzero(finite))
        if count:
            code = "non_finite_gradient" if scope == "activation_gradient" else f"non_finite_{scope}"
            label = " ".join(part for part in (layer_id, parameter, scope.replace("_", " ")) if part)
            self._pending.append(DiagnosticFinding(
                code, "critical", scope, float(count), 0.0, ctx.step, None,
                f"{label.title()} contains non-finite values.", layer_id, parameter,
                stage=ctx.stage,
            ))

    def forward(self, ctx):
        for index, layer in enumerate(ctx.model.layers):
            layer_id = self._layer_id(index, layer)
            output = getattr(layer, "output", None)
            activation = None
            if self._sampled and output is not None:
                activation = tensor_stats(output, histogram_bins=self.activation_bins)
            self._check("activation", output, ctx, stats=activation, layer_id=layer_id)
            if self._sampled:
                inputs = getattr(layer, "inputs", None)
                details = self._activation_specific(layer, output, activation, index)
                if (
                    isinstance(layer, Sigmoid) and index == len(ctx.model.layers) - 1
                    and isinstance(ctx.model.loss, BinaryCrossEntropy)
                ):
                    details["classifier_output"] = True
                self._current.append(LayerSnapshot(
                    layer_id, index, f"{type(layer).__name__} {index + 1:02d}",
                    type(layer).__name__, None if inputs is None else np.shape(inputs),
                    None if activation is None else activation.shape, activation, None, (),
                    details, ctx.step,
                ))
        if self._sampled:
            output = ctx.logs.get("output")
            self._prediction = self._current[-1].activation if self._current else self._stats(output)

    def loss(self, ctx):
        self._check("loss", ctx.logs.get("loss"), ctx)
        components = getattr(ctx.model.loss, "monitoring_components", None)
        if self._sampled and components is not None:
            self._loss_components = scalar_logs(components(), allow_nonfinite=True)
        if self._sampled and ctx.batch is not None:
            self._target_distribution = self._class_distribution(
                ctx.model.loss, ctx.logs.get("output"), ctx.batch[1]
            )

    def backward(self, ctx):
        last = len(ctx.model.layers) - 1
        fused = getattr(ctx.model, "softmax_classifier_output", None)
        for index, layer in enumerate(ctx.model.layers):
            layer_id = self._layer_id(index, layer)
            # The fused backward pass has a logit gradient, which is the
            # gradient with respect to the final Softmax layer's input.
            source = fused if fused is not None and index == last else layer
            dinputs = getattr(source, "dinputs", None)
            activation_gradient = self._stats(dinputs) if self._sampled and dinputs is not None else None
            self._check("activation_gradient", dinputs, ctx, stats=activation_gradient, layer_id=layer_id)
            parameters = []
            for name in ("weights", "biases"):
                parameter = getattr(layer, name, None)
                if parameter is None:
                    continue
                gradient = getattr(layer, f"d{name}", None)
                stats = self._stats(gradient) if self._sampled and gradient is not None else None
                self._check("gradient", gradient, ctx, stats=stats, layer_id=layer_id, parameter=name)
                if self._sampled:
                    parameters.append((name, stats))
            if self._sampled:
                self._current[index] = replace(
                    self._current[index], activation_gradient=activation_gradient,
                )
                self._gradients[index] = parameters

    def update_begin(self, ctx):
        if self._updates:
            self._before = {
                (index, name): np.array(getattr(ctx.model.layers[index], name), copy=True)
                for index, parameters in self._gradients.items()
                for name, _ in parameters
            }

    def update(self, ctx):
        for index, layer in enumerate(ctx.model.layers):
            layer_id = self._layer_id(index, layer)
            if not self._sampled:
                for name in ("weights", "biases"):
                    parameter = getattr(layer, name, None)
                    if parameter is not None:
                        self._check("parameter", parameter, ctx, layer_id=layer_id, parameter=name)
                continue
            parameters = []
            for name, gradient in self._gradients[index]:
                parameter = getattr(layer, name, None)
                if parameter is None:
                    continue
                stats = self._stats(parameter)
                self._check("parameter", parameter, ctx, stats=stats, layer_id=layer_id, parameter=name)
                parameters.append(self._parameter(
                    ctx.model.optimizer, layer, name, parameter, stats, gradient,
                    self._before.get((index, name)),
                ))
            self._current[index] = replace(self._current[index], parameters=tuple(parameters))
        self._before.clear()
        self._step_active = False
        if self._sampled:
            self._layers = tuple(self._current)
        self._samples += self._batch_size or 0
        now = time.perf_counter()
        timing = self._timing(now, ctx)
        timing["step_seconds"] = now - self._step_started
        edge = ctx.run_step in (1, ctx.total_steps)
        analyze_scalars = (
            edge
            or ctx.run_step % self.settings.diagnostic_every == 0
        )
        analyze_layers = self._sampled and (
            edge or ctx.run_step - self._diagnosed_layer_step >= self.settings.diagnostic_every
        )
        if analyze_layers:
            self._diagnosed_layer_step = ctx.run_step
        self._latest_step = self._snapshot(
            ctx, "update_end", timing, tuple(self._current),
            input_stats=self._input, target_stats=self._target,
            prediction_stats=self._prediction, batch_size=self._batch_size,
            target_distribution=self._target_distribution,
            loss_components=self._loss_components,
            analyze_scalars=analyze_scalars, analyze_layers=analyze_layers,
        )

    def epoch(self, ctx):
        now = time.perf_counter()
        timing = self._timing(now, ctx)
        timing["epoch_seconds"] = now - self._epoch_started
        last = self._latest_step
        input_stats = last.input_stats if last is not None else None
        target_stats = last.target_stats if last is not None else None
        snapshot = self._snapshot(
            ctx, "epoch_end", timing, self._layers, input_stats=input_stats,
            target_stats=target_stats, batch_size=None if last is None else last.batch_size,
        )
        self._latest_epoch = snapshot
        for metrics, best in (
            (snapshot.training_metrics, self._best_training),
            (snapshot.validation_metrics, self._best_validation),
        ):
            for name, mode in self._best_modes.items():
                value = metrics.get(name)
                if value is not None and math.isfinite(value):
                    compare = min if mode == "min" else max
                    best[name] = compare(value, best.get(name, value))

    def finish(self, ctx):
        try:
            incomplete = None
            if self._step_active:
                incomplete = self._snapshot(
                    ctx, ctx.last_stage or "incomplete_step", self._timing(time.perf_counter(), ctx),
                    tuple(self._current), incomplete=True, input_stats=self._input, target_stats=self._target,
                    prediction_stats=self._prediction, batch_size=self._batch_size,
                    target_distribution=self._target_distribution,
                    loss_components=self._loss_components,
                )
            best_training = self._best_training
            if not best_training and self._latest_step is not None:
                trend = self._latest_step.convergence
                if trend is not None and trend.best is not None:
                    best_training = {"batch_loss": trend.best}
            self.summary = TrainingSummary(
                self._run_id, ctx.status, ctx.completed_epochs,
                ctx.completed_steps,
                time.perf_counter() - self._started, self._latest_step, self._latest_epoch,
                best_training, self._best_validation, self.findings,
                None if self.path is None else str(self.path),
                incomplete, ctx.last_stage,
                monitoring_seconds=self.monitoring_seconds,
                paused_seconds=self.paused_seconds,
                delay_seconds=ctx.delay_seconds,
            )
            if self._file is not None:
                self._write({"stage": "train_end", **self.summary.to_dict()})
        finally:
            self._before.clear()
            self._current.clear()
            self._gradients.clear()
            self._inactive_runs.clear()
            if self._file is not None:
                self._file.close()
                self._file = None

    def _timing(self, now, ctx):
        wall = now - self._started
        elapsed = max(0.0, wall - self.paused_seconds)
        timing = {"elapsed_seconds": wall, "paused_seconds": self.paused_seconds,
                  "delay_seconds": ctx.delay_seconds}
        if elapsed > 0 and self._samples:
            timing["samples_per_second"] = self._samples / elapsed
        if 0 < ctx.run_step <= ctx.total_steps:
            timing["eta_seconds"] = elapsed / ctx.run_step * (ctx.total_steps - ctx.run_step)
        if ctx.stage == "update_end":
            timing.update(ctx.timing)
        return timing

    def _snapshot(self, ctx, stage, timing, layers, *, analyze_scalars=True, analyze_layers=True,
                  incomplete=False, **data):
        values = scalar_logs(ctx.logs, allow_nonfinite=True)
        lr = values.pop("lr", None)
        validation = {key[4:]: value for key, value in values.items() if key.startswith("val_")}
        training = {key: value for key, value in values.items() if not key.startswith("val_")}
        optimizer = getattr(ctx.model, "optimizer", None)
        evidence = tuple(self._pending)
        self._pending.clear()
        trend = None
        if not incomplete:
            readings = _DiagnosticInput(ctx.step, stage, training, validation, layers)
            trend = self._analyzer.observe_loss(readings)
            if analyze_scalars or analyze_layers:
                evidence += self._analyzer.analyze(
                    readings, include_tensor_health=False, trend=trend,
                    analyze_scalars=analyze_scalars, analyze_layers=analyze_layers,
                )
        snapshot = TrainingSnapshot(
            run_id=self._run_id, epoch=ctx.epoch,
            batch=0 if stage == "epoch_end" else ctx.batch_index,
            global_step=ctx.step, total_steps=ctx.total_steps, stage=stage,
            training_metrics=training, validation_metrics=validation,
            learning_rate=lr, timing=timing, layers=layers,
            findings=self._remember(evidence) if evidence else (), convergence=trend,
            optimizer_step=getattr(optimizer, "iterations", None),
            loss_reduction=("sample_mean" if stage == "epoch_end" and self._loss_reduction == "sum"
                            else self._loss_reduction),
            run_step=ctx.run_step, **data,
        )

        if incomplete:
            return snapshot
        self._history.append(snapshot)
        if self._file is not None:
            self._write(snapshot.to_dict())
        return snapshot

    def _remember(self, evidence):
        new = []
        for finding in evidence:
            key = (finding.code, finding.scope, finding.layer_id, finding.parameter_name)
            previous = self._findings.pop(key, None)
            if previous is None:
                new.append(finding)
            else:
                finding = replace(finding, occurrences=previous.occurrences + 1,
                                  first_step=previous.first_step or previous.step)
            self._findings[key] = finding
            if len(self._findings) > self.settings.finding_limit:
                self._findings.popitem(last=False)
        return tuple(new)

    def _write(self, record):
        self._file.write(json.dumps(json_safe(record), allow_nan=False) + "\n")

    def _parameter(self, optimizer, layer, name, parameter, stats, gradient, before):
        previous = update = ratio = None
        if before is not None:
            previous = self._stats(before)
            with np.errstate(over="ignore", invalid="ignore"):
                update = self._stats(np.subtract(parameter, before, dtype=np.float64))
            if (
                previous.l2_norm is not None and previous.l2_norm > 1e-12
                and update.l2_norm is not None and math.isfinite(previous.l2_norm)
                and not previous.non_finite_count and not update.non_finite_count
            ):
                ratio = update.l2_norm / (previous.l2_norm + 1e-12)
        inspect_state = getattr(optimizer, "monitoring_state", None)
        optimizer_state = {}
        if before is not None and self.settings.optimizer_state and inspect_state is not None:
            optimizer_state = {
                key: self._stats(value) for key, value in inspect_state(layer, name).items()
            }
        return ParameterObservation(
            name, stats, gradient, update, None if previous is None else previous.l2_norm,
            ratio, optimizer_state, previous,
        )

    def _activation_specific(self, layer, output, stats, index):
        if output is None:
            return {}
        array = np.asarray(output)
        if not array.size or stats.finite_fraction != 1.0:
            self._inactive_runs.pop(index, None)
            return {}
        if isinstance(layer, ReLU):
            inactive = array <= 0
            neurons = np.all(inactive, axis=0)
            runs = self._inactive_runs.get(index)
            if runs is None or runs.shape != neurons.shape:
                runs = np.zeros(neurons.shape, dtype=np.intp)
            runs = np.where(neurons, runs + 1, 0)
            self._inactive_runs[index] = runs
            persistent = runs >= self._analyzer.config.persistence_steps
            return {"inactive_fraction": float(np.mean(inactive)),
                    "persistently_inactive_fraction": float(np.mean(persistent))}
        if isinstance(layer, Sigmoid):
            return {"saturated_fraction": float(np.mean((array <= 0.05) | (array >= 0.95)))}
        if isinstance(layer, Tanh):
            return {"saturated_fraction": float(np.mean(np.abs(array) >= 0.95))}
        if isinstance(layer, Softmax) and array.ndim == 2:
            entropy = -np.sum(array * np.log(np.clip(array, 1e-12, 1.0)), axis=1)
            return {"mean_confidence": float(np.mean(np.max(array, axis=1))),
                    "mean_entropy": float(np.mean(entropy))}
        return {}

    @staticmethod
    def _class_distribution(loss, output, targets):
        if not isinstance(loss, (BinaryCrossEntropy, CategoricalCrossEntropy)):
            return None
        targets, output = np.asarray(targets), np.asarray(output)
        if targets.size == 0 or targets.dtype.kind not in "biuf" or not np.isfinite(targets).all():
            return None
        if isinstance(loss, CategoricalCrossEntropy) and output.ndim == 2:
            classes = output.shape[1]
            if targets.ndim == 1 or (targets.shape == (len(targets), 1) and classes > 1):
                labels = targets.ravel()
                if np.all((0 <= labels) & (labels < classes) & (labels == np.floor(labels))):
                    return tuple(float(x) / len(labels) for x in np.bincount(
                        labels.astype(np.intp), minlength=classes,
                    ))
                return None
        if np.any((targets < 0) | (targets > 1)):
            return None
        return tuple(float(x) for x in np.atleast_1d(np.mean(targets, axis=0)))
