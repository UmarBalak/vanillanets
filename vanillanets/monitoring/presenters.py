"""Configuration-aware presentation of normalized monitor events."""

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .config import MonitoringConfig
from .events import MonitorEvent


def _diagnostic_action(code):
    actions = {
        "loss_spike": "If spikes repeat, try a lower learning rate.",
        "stalled_convergence": "Compare recent epoch losses and check whether weights are changing.",
        "potential_overfitting": "Compare validation performance with an earlier checkpoint.",
        "weak_gradient_flow": "Inspect the first layer where gradients shrink and check its activation range.",
        "exploding_gradient": "Check input scaling and try a lower learning rate.",
        "persistent_inactive_neurons": "Check whether this layer receives mostly negative inputs before ReLU.",
        "saturated_activation": "Check input scaling and the size of the initial weights.",
        "large_parameter_update": "Compare the weight before and after the update. If jumps repeat, lower the learning rate.",
        "negligible_parameter_update": "Check whether gradients or the current learning rate are near zero.",
    }
    if code.startswith("non_finite") or code == "nan_or_inf":
        return "Inspect the affected batch for missing or infinite values and trace the first non-finite output."
    return actions.get(code, "Inspect this batch and compare it with the preceding update.")


@dataclass(frozen=True)
class RunSummary:
    title: str
    duration: str
    readings: Tuple[Tuple[str, Dict[str, str]], ...]
    notes: Tuple[str, ...]
    timing: str = ""

    def lines(self, *, compact=False):
        rows = self.readings[-1:] if compact else self.readings
        details = tuple(f"{label}  " + "  ".join(f"{name} {value}" for name, value in row.items())
                        for label, row in rows)
        if compact:
            return (f"{self.title}   {self.duration}", self.timing, *details)
        return (self.title, self.duration, self.timing, *details, *self.notes)


@dataclass(frozen=True)
class MonitorPresentation:
    """Renderer-neutral monitor presentation."""

    kind: str
    detail_level: str
    epoch: int
    batch: int
    batches: int
    step: int
    total_epochs: int
    loss: Optional[float]
    metrics: Dict[str, float]
    validation: Dict[str, float]
    learning_rate: Optional[float]
    eta: Optional[float]
    health: List[Dict[str, Any]]
    loss_history: Tuple[float, ...]
    show_epoch_progress: bool
    show_batch_progress: bool
    show_step: bool
    show_samples: bool
    run_epoch: Optional[int] = None
    run_step: Optional[int] = None
    total_steps: int = 0
    elapsed: Optional[float] = None
    layer_step: Optional[int] = None
    layer_rows: Tuple[Tuple[str, ...], ...] = ()
    layer_columns: Tuple[str, ...] = ()
    gradient_flow: Tuple[str, ...] = ()
    extra_trends: Tuple[Tuple[str, tuple], ...] = ()
    validation_trends: Tuple[Tuple[str, tuple], ...] = ()
    full_layer_table: bool = False
    show_health: bool = False
    observation_details: Tuple[str, ...] = ()
    validation_epoch: Optional[int] = None
    smoothed: bool = False
    last_epoch_metrics: Optional[tuple] = None
    focused: bool = False
    activation_note: str = ""

    def line(self, *, sparkline: str = "") -> str:
        parts = []
        if self.show_epoch_progress:
            display_epoch = self.run_epoch if self.run_epoch is not None else self.epoch
            parts.append(f"epoch {display_epoch}/{self.total_epochs}")
        if self.show_batch_progress and self.batches > 1:
            parts.append(f"batch {self.batch}/{self.batches}")
        if self.show_step:
            parts.append(self.step_label())
        if self.loss is not None:
            parts.append(f"loss={self._format_value(self.loss, 'loss')}")
        for name, value in self.metrics.items():
            parts.append(f"{name}={self._format_value(value, 'metric')}")
        if self.validation:
            readings = "  ".join(f"{name}={self._format_value(value, 'metric')}"
                                 for name, value in self.validation.items())
            if self.validation_epoch is not None:
                readings = f"validation epoch {self.validation_epoch}  {readings}"
            parts.append(readings)
        if self.learning_rate is not None:
            parts.append(f"lr={self._format_value(self.learning_rate, 'lr')}")
        if self.eta is not None:
            parts.append(f"eta={self.eta:{self._precision('eta')}}s")
        if self.elapsed is not None:
            parts.append(f"elapsed={self.elapsed:.1f}s")
        if sparkline:
            parts.append(f"trend={sparkline}")
        if self.health:
            kinds = ", ".join(issue.get("label", issue.get("kind", "issue")) for issue in self.health)
            parts.append(f"health={kinds}")
        if self.layer_step is not None and not self.focused:
            first, last = self.layer_rows[0], self.layer_rows[-1]
            layers = first[:1] + last[:1] if first != last else first[:1]
            gradients = (first[3], last[3]) if first != last else (first[3],)
            readings = ", ".join(f"{name} {rms}" for name, rms in zip(layers, gradients))
            parts.append(f"step {self.layer_step} layer-input grad RMS {readings}")
        return "  ".join(parts)

    def step_label(self):
        if self.total_steps > 0 and self.run_step is not None:
            label = f"step {self.run_step}/{self.total_steps}"
            return label if self.run_step == self.step else f"{label} (global {self.step})"
        return f"step {self.step}"

    def progress(self):
        if self.total_steps and self.run_step is not None:
            return min(1.0, self.run_step / self.total_steps)
        return None

    def metric_rows(self):
        current = {}
        if self.loss is not None:
            current["Loss"] = self._format_value(self.loss, "loss")
        for name, value in self.metrics.items():
            current[_metric_label(name)] = self._display_metric(name, value)
        if self.learning_rate is not None:
            current["Learning rate"] = self._format_value(self.learning_rate, "lr")
        rows = [("Epoch" if self.kind == "epoch" else "Batch", current)] if current else []
        if self.kind == "step" and self.last_epoch_metrics:
            epoch, readings = self.last_epoch_metrics
            row = {_metric_label(name): self._display_metric(name, value)
                   for name, value in readings.items() if name in self.metrics or
                   (name == "loss" and self.loss is not None)}
            if row:
                rows.append((f"Training (epoch {epoch})", row))
        if self.validation:
            label = "Validation"
            if self.validation_epoch is not None:
                label += f" (epoch {self.validation_epoch})"
            rows.append((label, {
                _metric_label(name[4:]): self._display_metric(name[4:], value)
                for name, value in self.validation.items()
            }))
        return rows

    def _display_metric(self, name, value):
        if name == "accuracy" and math.isfinite(value):
            return f"{value:.2%}"
        return self._format_value(value, "loss" if name == "loss" else "metric")

    def _format_value(self, value: float, kind: str) -> str:
        if not math.isfinite(value):
            return str(value)
        if kind == "loss" and 0 < abs(value) < 1e-4:
            return f"{value:.3g}"
        return f"{value:{self._precision(kind)}}"

    def _precision(self, kind: str) -> str:
        if self.detail_level == "debug":
            return {
                "loss": ".9f",
                "metric": ".8f",
                "lr": ".9g",
                "eta": ".2f",
            }[kind]
        if self.detail_level == "detailed":
            return {
                "loss": ".7f",
                "metric": ".6f",
                "lr": ".6g",
                "eta": ".1f",
            }[kind]
        return {
            "loss": ".5f",
            "metric": ".4f",
            "lr": ".3g",
            "eta": ".0f",
        }[kind]


class MonitorPresenter:
    """Apply scope, detail, concept focus, and sampling to events."""

    def present(
        self,
        event: MonitorEvent,
        config: MonitoringConfig,
        losses,
        *,
        started_at: Optional[float],
        run_epoch: Optional[int] = None,
        run_step: Optional[int] = None,
        total_steps: int = 0,
        total_epochs: Optional[int] = None,
        snapshot=None,
        layers=(),
        findings=(),
        metric_history=None,
        last_validation=None,
        smoothed=False,
        last_epoch_metrics=None,
    ) -> Optional[MonitorPresentation]:
        if event.kind == "step":
            if not config.scope.steps and not config.scope.batches:
                return None
        elif event.kind == "epoch":
            if not config.scope.epochs:
                return None

        concepts = set(config.focus.concepts)
        level = config.detail.level
        loss = None
        if "loss" in concepts and "loss" in event.logs:
            loss = float(event.logs["loss"])

        metrics: Dict[str, float] = {}
        validation: Dict[str, float] = {}
        validation_epoch = None
        if level != "minimal" and config.detail.metrics != "none":
            selected = set(config.focus.metrics)
            for name, value in event.logs.items():
                if name in ("loss", "lr"):
                    continue
                if name.startswith("val_"):
                    if "validation" in concepts:
                        validation[name] = float(value)
                    continue
                if "metrics" not in concepts:
                    continue
                if selected and name not in selected:
                    continue
                if config.detail.metrics == "selected" and not selected:
                    continue
                metrics[name] = float(value)
            if validation:
                validation_epoch = run_epoch if run_epoch is not None else event.epoch
            elif "validation" in concepts and last_validation is not None:
                validation_epoch, validation = last_validation

        learning_rate = None
        if (
            level != "minimal"
            and config.detail.learning_rate
            and "optimization" in concepts
            and "lr" in event.logs
        ):
            learning_rate = float(event.logs["lr"])

        eta = None
        if (
            level != "minimal"
            and config.detail.eta
            and "optimization" in concepts
            and started_at is not None
        ):
            if total_steps > 0 and run_step is not None:
                completed = max(0, min(run_step, total_steps))
                total = total_steps
            elif event.batches > 0:
                effective_epoch = run_epoch if run_epoch is not None else event.epoch
                completed = max(
                    0,
                    (effective_epoch - 1) * event.batches
                    + max(0, min(event.batch, event.batches)),
                )
                total = max(0, event.total_epochs * event.batches)
            else:
                completed = 0
                total = 0

            if 0 < completed < total:
                elapsed = max(0.0, time.perf_counter() - started_at)
                eta = elapsed / completed * (total - completed)
            elif total > 0 and completed >= total:
                eta = 0.0

        health = []
        show_health = level != "minimal" and config.detail.health and "health" in concepts
        if show_health:
            health = [
                {**issue, "label": str(issue.get("kind", "issue")).replace("_", " "),
                 "severity": "critical" if issue.get("kind") == "nan_or_inf" else "warning"}
                for issue in event.health[-3:]
            ]
            names = {layer.layer_id: layer.layer_name for layer in layers}
            for finding in reversed(findings):
                if finding.severity != "critical" and event.step - finding.step >= max(1, event.batches):
                    continue
                label = {"loss_spike": "Batch loss spike", "stalled_convergence": "Training loss plateau",
                         "saturated_activation": "Activation saturation"}.get(
                             finding.code, finding.code.replace("_", " ").capitalize()
                         )
                if finding.layer_id in names:
                    label = f"{names[finding.layer_id]}  {label}"
                if finding.code == "loss_spike" and finding.observed_value is not None:
                    label += f" ({finding.observed_value:.3g}"
                    if finding.threshold is not None:
                        label += f", threshold {finding.threshold:.3g}"
                    label += ")"
                label += f" at step {finding.step}"
                health.append({"kind": finding.code, "label": label, "severity": finding.severity})
            health.sort(key=lambda issue: {"critical": 0, "warning": 1, "info": 2}.get(issue["severity"], 3))
            health = list({issue["label"]: issue for issue in health}.values())
            for issue in health:
                issue["label"] += "  " + _diagnostic_action(issue.get("kind", ""))

        loss_history = ()
        if level != "minimal" and config.detail.loss_history and "loss" in concepts:
            loss_history = (
                losses
                if isinstance(losses, tuple)
                else tuple(losses)
            )

        layer_rows = ()
        columns = ()
        flow = ()
        if level != "minimal" and config.observations.detailed and layers:
            columns, layer_rows, flow = self._layers(layers, level in ("detailed", "debug"))
        extra = ()
        validation_trends = ()
        if metric_history and loss_history:
            extra = tuple((name, metric_history[name]) for name in metrics if name in metric_history)[:1]
            if "validation" in concepts and config.detail.metrics != "none":
                validation_trends = tuple(
                    (name, metric_history[f"val_{name}"])
                    for name in ("loss", *(name for name, _ in extra))
                    if f"val_{name}" in metric_history
                )

        activation_note = ""
        for layer in layers if layer_rows else ():
            fraction = layer.activation_specific.get("inactive_fraction")
            if fraction is not None:
                activation_note = (f"{layer.layer_name} at step {layer.observation_step}: "
                                   f"{fraction:.1%} of outputs were zero on this batch.")
                break
        return MonitorPresentation(
            focused=config.profile == "learning",
            activation_note=activation_note,
            kind=event.kind,
            detail_level=level,
            epoch=event.epoch,
            batch=event.batch,
            batches=event.batches,
            step=event.step,
            total_epochs=event.total_epochs if total_epochs is None else total_epochs,
            loss=loss,
            metrics=metrics,
            validation=validation,
            learning_rate=learning_rate,
            eta=eta,
            health=health,
            loss_history=loss_history,
            show_epoch_progress=config.scope.epochs,
            show_batch_progress=config.scope.batches and event.batches > 1,
            show_step=config.scope.steps and level != "minimal",
            show_samples=level == "debug",
            run_epoch=run_epoch,
            run_step=run_step,
            total_steps=total_steps,
            elapsed=None if snapshot is None else snapshot.timing.get("elapsed_seconds"),
            layer_step=layers[0].observation_step if layer_rows else None,
            layer_rows=layer_rows,
            layer_columns=columns,
            gradient_flow=flow,
            extra_trends=extra,
            validation_trends=validation_trends,
            full_layer_table=config.detail.full_layer_table,
            show_health=show_health,
            validation_epoch=validation_epoch,
            smoothed=smoothed,
            last_epoch_metrics=last_epoch_metrics,
            observation_details=self._details(snapshot) if level in ("detailed", "debug") else (),
        )

    @staticmethod
    def _details(snapshot):
        if snapshot is None:
            return ()
        lines = []
        for label, stats in (("Input", snapshot.input_stats), ("Prediction", snapshot.prediction_stats)):
            if stats is None or stats.mean is None:
                continue
            shape = " x ".join(map(str, stats.shape))
            lines.append(f"{label}  {shape}  {stats.dtype}  mean {stats.mean:.3g}  std {stats.std:.3g}")
        timings = []
        for stage in ("forward", "backward", "update"):
            seconds = snapshot.timing.get(f"{stage}_seconds")
            if seconds is not None:
                timings.append(f"{stage} {seconds * 1000:.2f}ms")
        if timings:
            lines.append("Stage timing  " + "  ".join(timings))
        return tuple(lines)

    @staticmethod
    def _layers(layers, detailed):
        def number(value):
            return "-" if value is None else f"{value:.3g}"

        def rms(stats):
            return None if stats is None else stats.rms

        columns = ("Layer", "Output", "Act. RMS", "Input grad RMS")
        if detailed:
            columns += ("Weight L2", "Weight grad RMS", "Update ratio", "Inactive / saturated")
        rows = []
        for layer in layers:
            shape = "-" if layer.output_shape is None else " x ".join(map(str, layer.output_shape))
            row = (layer.layer_name, shape, number(rms(layer.activation)),
                   number(rms(layer.activation_gradient)))
            if detailed:
                weight = next((p for p in layer.parameters if p.name == "weights"), None)
                activation = layer.activation_specific
                fraction = activation.get("inactive_fraction", activation.get("saturated_fraction"))
                row += (number(None if weight is None else weight.parameter.l2_norm),
                        number(None if weight is None else rms(weight.gradient)),
                        number(None if weight is None else weight.update_to_parameter_ratio),
                        "-" if fraction is None else f"{fraction:.0%}")
            rows.append(row)
        flow = ()
        if detailed:
            gradients = [rms(layer.activation_gradient) for layer in layers]
            positive = [math.log10(value) for value in gradients if value and math.isfinite(value)]
            if positive:
                floor = min(positive) - 1
                span = max(positive) - floor
                flow = tuple(
                    f"{layer.layer_name}  " +
                    ("#" * max(1, round(12 * (math.log10(value) - floor) / span))
                     if value and math.isfinite(value) else "") + f"  {number(value)}"
                    for layer, value in zip(layers, gradients)
                )
        return columns, tuple(rows), flow

    @staticmethod
    def summary(summary, config, extra_rows=None):
        def readings(values):
            return {
                _metric_label(name): f"{value:.2%}" if name == "accuracy" and math.isfinite(value) else f"{value:.5g}"
                for name, value in values.items()
            }

        rows = []
        notes = []
        finals = [summary.latest_epoch] if summary.latest_epoch is not None else []
        if summary.latest_step is not None and (
            not finals or summary.latest_step.global_step > finals[0].global_step
        ):
            finals.append(summary.latest_step)
        for final in finals:
            training = readings(final.training_metrics)
            validation = readings(final.validation_metrics)
            if training:
                label = "Training" if final.stage == "epoch_end" else "Batch"
                rows.append((label, training))
            if validation:
                rows.append(("Validation", validation))
        if extra_rows:
            rows.extend((label, readings(values)) for label, values in extra_rows.items())
        if summary.status in ("failed", "interrupted") and summary.last_stage:
            notes.append(f"Last stage {summary.last_stage.replace('_', ' ')}")
        if summary.findings and config.detail.health:
            significant = sorted(reversed(summary.findings), key=lambda finding: finding.severity != "critical")
            for finding in significant[:3]:
                note = f"{finding.code.replace('_', ' ').capitalize()} at step {finding.step}"
                if finding.observed_value is not None:
                    note += f"  observed {finding.observed_value:.4g}"
                if finding.threshold is not None:
                    note += f"  threshold {finding.threshold:.4g}"
                notes.append(note + "  " + _diagnostic_action(finding.code))
        if summary.recording_path:
            notes.append(f"Recording {summary.recording_path}")
        if config.detail.full_layer_table:
            sampled = next((snap.layers for snap in reversed(finals) if snap.layers), ())
            if sampled:
                columns, layer_rows, _ = MonitorPresenter._layers(sampled, detailed=True)
                notes.append(f"Layer diagnostics  Sampled step {sampled[0].observation_step}")
                notes.append("  ".join(columns))
                notes.extend("  ".join(row) for row in layer_rows)
        return RunSummary(
            f"VanillaNets  {summary.status.capitalize()}",
            f"{summary.completed_epochs} epoch{'s' if summary.completed_epochs != 1 else ''}  "
            f"{summary.completed_steps} step{'s' if summary.completed_steps != 1 else ''}  "
            f"{summary.duration_seconds:.2f}s",
            tuple(rows), tuple(notes),
            f"Training {summary.training_seconds:.3f}s   Monitor {summary.monitoring_seconds:.3f}s   "
            f"Delay {summary.delay_seconds:.3f}s   Paused {summary.paused_seconds:.3f}s",
        )


def _metric_label(name):
    return name.upper() if name in ("mae", "rmse", "r2") else name.replace("_", " ").capitalize()


def loss_chart(values, total_steps, width, *, ascii_only=False, empty=" ", unit_interval=False):
    """Project retained observations onto their actual step columns."""
    positions = (value if isinstance(value, tuple) else (i, value)
                 for i, value in enumerate(values, 1))
    points = [(step, value) for step, value in positions if value is not None]
    finite = [value for _, value in points if math.isfinite(value)]
    glyphs = "._-:=+*#"
    if width <= 0 or not points:
        return empty * max(0, width), ""

    start = 1 if total_steps > 0 else min(step for step, _ in points)
    end = total_steps if total_steps > 0 else max(step for step, _ in points)
    lo = min(finite, default=0.0)
    hi = max(finite, default=0.0)
    unit_interval = unit_interval and 0 <= lo <= hi <= 1
    use_log = not unit_interval and lo > 0 and hi / lo >= 8.0
    scale = max(abs(lo), abs(hi)) or 1.0

    def transform(value):
        if unit_interval:
            return value
        return math.log(value) if use_log else value / scale

    low, high = (0.0, 1.0) if unit_interval else (transform(lo), transform(hi))
    buckets = {}
    for step, value in points:
        if start <= step <= end:
            col = (step - start) * (width - 1) // max(1, end - start)
            buckets.setdefault(col, []).append(value)
    chars = [empty] * width
    for col, bucket in buckets.items():
        if any(not math.isfinite(value) for value in bucket):
            chars[col] = "!"
        else:
            minimum, maximum = transform(min(bucket)), transform(max(bucket))
            if low == high:
                bottom = top = 3 / 7
            else:
                bottom = (minimum - low) / (high - low)
                top = (maximum - low) / (high - low)
            if not ascii_only:
                left_dots = (0x40, 0x4, 0x2, 0x1)
                right_dots = (0x80, 0x20, 0x10, 0x8)
                chars[col] = chr(0x2800 | left_dots[round(bottom * 3)] | right_dots[round(top * 3)])
            else:
                extreme = top if top - 0.5 >= 0.5 - bottom else bottom
                chars[col] = glyphs[round(extreme * (len(glyphs) - 1))]
    bounds = f"min {lo:.3g} max {hi:.3g}" if finite else ""
    if unit_interval:
        bounds = "0–100%" if not ascii_only else "0-100%"
    if use_log:
        bounds += " (log)"
    if any(not math.isfinite(value) for _, value in points):
        bounds = f"{bounds} non-finite!".strip()
    return "".join(chars), bounds
