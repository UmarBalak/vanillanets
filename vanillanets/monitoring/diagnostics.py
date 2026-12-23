"""Deterministic diagnostics for observations at their original lifecycle stages."""

import math
from collections import deque
from dataclasses import replace

from .config import DiagnosticConfig
from .observations import DiagnosticFinding, LossTrend


class DiagnosticAnalyzer:
    """Attach measured evidence to advisory findings."""

    def __init__(self, *, config=None, **overrides):
        self.config = replace(config or DiagnosticConfig(), **overrides)
        self.reset()

    def reset(self):
        self._persistence = {}
        self._loss = {}
        self._prior_epoch_pair = None
        self._prior_mean = None

    def observe_loss(self, snapshot):
        metric = snapshot.training_metrics.get("loss")
        if metric is None or not math.isfinite(metric):
            return None
        key = snapshot.stage
        window, best, reference, last_improvement, index, prior_mean = self._loss.get(
            key, (None, math.inf, math.inf, 0, 0, None)
        )
        if window is None:
            window = deque(maxlen=self.config.convergence_window)
        index += 1
        self._prior_mean = prior_mean
        if metric < reference - self.config.min_improvement:
            reference = metric
            last_improvement = index
        best = min(best, metric)
        window.append(metric)
        try:
            mean = math.fsum(window) / len(window)
        except OverflowError:
            scale = max(map(abs, window))
            mean = math.fsum(value / scale for value in window) / len(window) * scale
        self._loss[key] = (window, best, reference, last_improvement, index, mean)
        return LossTrend(
            best, mean,
            window[-1] - window[0] if len(window) > 1 else None,
            index - last_improvement,
        )

    def analyze(self, snapshot, *, include_tensor_health=True, trend=None,
                analyze_scalars=True, analyze_layers=True):
        findings = []
        config = self.config
        step = snapshot.global_step

        def add(code, scope, value, threshold, text, *, layer=None, parameter=None,
                persistence=None, severity="warning", stage=None):
            findings.append(DiagnosticFinding(
                code, severity, scope, value, threshold, step, persistence, text,
                None if layer is None else layer.layer_id, parameter, stage or snapshot.stage,
            ))

        def non_finite(stats, scope, layer=None, parameter=None):
            if stats is not None and stats.non_finite_count:
                add(f"non_finite_{scope}", scope, float(stats.non_finite_count), 0.0,
                    f"{scope.replace('_', ' ').capitalize()} contains non-finite values.",
                    layer=layer, parameter=parameter, severity="critical")

        if include_tensor_health:
            non_finite(snapshot.input_stats, "input")
            non_finite(snapshot.target_stats, "target")
            loss = snapshot.training_metrics.get("loss")
            if loss is not None and not math.isfinite(loss):
                add("non_finite_loss", "loss", None, None, "Loss is non-finite.", severity="critical")

        if snapshot.stage == "epoch_end":
            validation = snapshot.validation_metrics.get("loss")
            train = snapshot.training_metrics.get("loss")
            if train is not None and not math.isfinite(train) and not include_tensor_health:
                add("non_finite_loss", "epoch_loss", None, None,
                    "Epoch loss is non-finite.", severity="critical")
            if validation is not None and not math.isfinite(validation):
                add("non_finite_loss", "validation_loss", None, None,
                    "Validation loss is non-finite.", severity="critical")
            if (
                trend is not None and trend.best > config.min_improvement
                and trend.since_improvement >= config.persistence_steps
            ):
                add("stalled_convergence", "epoch_loss", trend.rolling_mean,
                    config.min_improvement, "Epoch loss has stopped improving at the configured tolerance.",
                    persistence=trend.since_improvement, severity="info")
            if validation is not None and train is not None and all(map(math.isfinite, (train, validation))):
                prior = self._prior_epoch_pair
                self._prior_epoch_pair = (train, validation)
                if prior is not None:
                    diverged = (
                        train < prior[0] - config.min_improvement
                        and validation > prior[1] + config.min_improvement
                    )
                    count = self._count(("validation_gap",), diverged)
                    if count >= config.persistence_steps:
                        add("potential_overfitting", "validation_loss", validation, prior[1],
                            "Validation loss has risen while training loss has fallen.",
                            persistence=count)
            return tuple(findings)

        loss = snapshot.training_metrics.get("loss")
        if analyze_scalars and trend is not None and self._prior_mean is not None and self._prior_mean > 0:
            threshold = max(self._prior_mean * config.spike_factor,
                            self._prior_mean + config.min_loss_spike)
            if loss > threshold:
                add("loss_spike", "loss", loss, threshold,
                    "Batch loss has jumped above the recent mean.", stage="loss_end")

        layers = [layer for layer in snapshot.layers if layer.observation_step == step] if analyze_layers else []
        reference = self._rms(layers[-1].activation_gradient) if layers else None
        for layer in layers:
            if include_tensor_health:
                non_finite(layer.activation, "activation", layer)
                non_finite(layer.activation_gradient, "activation_gradient", layer)
            value = self._rms(layer.activation_gradient)
            if value is not None:
                weak = (reference is not None and reference > 0 and value < reference * config.gradient_flow_ratio
                        and value < config.weak_gradient_threshold)
                count = self._count((layer.layer_id, "gradient_flow"), weak)
                if count >= config.persistence_steps:
                    add("weak_gradient_flow", "activation_gradient", value,
                        config.weak_gradient_threshold,
                        "Layer-input gradient RMS is persistently small relative to the final layer.",
                        layer=layer, persistence=count, stage="backward_end")
                if value > config.exploding_gradient_threshold:
                    add("exploding_gradient", "activation_gradient", value,
                        config.exploding_gradient_threshold,
                        "Layer-input gradient RMS exceeds the configured limit.",
                        layer=layer, stage="backward_end")

            inactive = layer.activation_specific.get("persistently_inactive_fraction")
            if inactive is not None and inactive >= config.dead_relu_threshold:
                add("persistent_inactive_neurons", "activation", inactive, config.dead_relu_threshold,
                    "The same ReLU units stayed inactive across sampled batches.",
                    layer=layer, persistence=config.persistence_steps, stage="forward_end")
            saturation = layer.activation_specific.get("saturated_fraction")
            if saturation is not None and not layer.activation_specific.get("classifier_output"):
                count = self._count((layer.layer_id, "saturation"), saturation >= config.saturation_threshold)
                if count >= config.persistence_steps:
                    add("saturated_activation", "activation", saturation, config.saturation_threshold,
                        "Activations are repeatedly near the limits of the activation function.",
                        layer=layer, persistence=count, stage="forward_end")

            for parameter in layer.parameters:
                if include_tensor_health:
                    non_finite(parameter.gradient, "gradient", layer, parameter.name)
                    non_finite(parameter.parameter, "parameter", layer, parameter.name)
                gradient = self._rms(parameter.gradient)
                if gradient is not None and gradient > config.exploding_gradient_threshold:
                    add("exploding_gradient", "gradient", gradient, config.exploding_gradient_threshold,
                        "Parameter-gradient RMS exceeds the configured limit.",
                        layer=layer, parameter=parameter.name, stage="backward_end")
                ratio = parameter.update_to_parameter_ratio
                if ratio is None:
                    continue
                count = self._count((layer.layer_id, parameter.name, "update"),
                                    ratio < config.negligible_update_threshold and bool(gradient))
                if ratio > config.large_update_threshold:
                    add("large_parameter_update", "parameter_update", ratio,
                        config.large_update_threshold, "The update is large relative to the prior parameter norm.",
                        layer=layer, parameter=parameter.name)
                if count >= config.persistence_steps:
                    add("negligible_parameter_update", "parameter_update", ratio,
                        config.negligible_update_threshold,
                        "Updates have stayed small relative to the parameter norm despite nonzero gradients.",
                        layer=layer, parameter=parameter.name, persistence=count)
        return tuple(findings)

    def _count(self, key, active):
        count = self._persistence.get(key, 0) + 1 if active else 0
        self._persistence[key] = count
        return count

    @staticmethod
    def _rms(stats):
        if stats is not None and not stats.non_finite_count:
            return stats.rms
        return None
