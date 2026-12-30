"""LiveMonitor callback facade for configurable CLI monitoring."""

import math
import os
import time
from collections import deque
from contextlib import contextmanager
from functools import wraps
from typing import Optional

from vanillanets.callbacks import Callback, TrainingContext

from .config import MonitoringConfig
from .dashboard import Dashboard, notebook_active
from .editor import EditorPanel
from .events import MonitorEvent
from .history import MetricSeries
from .inspection import StepInspection
from .pipeline import ObservationPipeline
from .presenters import MonitorPresenter
from .renderers import FallbackRenderer, InspectionAction, RichTerminalRenderer


def _measure_monitor(hook):
    """Count synchronous callback time, excluding interactive inspections."""
    @wraps(hook)
    def measured(self, ctx):
        pipeline = self._pipeline
        paused = pipeline.paused_seconds
        start = time.perf_counter()
        try:
            return hook(self, ctx)
        finally:
            elapsed = time.perf_counter() - start
            pipeline.monitoring_seconds += elapsed - (pipeline.paused_seconds - paused)
    return measured


class LiveMonitor(Callback):
    """Real-time CLI monitor with configurable scope and detail.

    completion_metrics(model) runs once after a completed fit and returns
    {row_label: {metric_name: numeric_value}} for the final results table.
    Accuracy is a fraction in [0, 1]. Interrupted and stopped runs skip it.
    """

    observes_training = True

    def __init__(
        self,
        *,
        profile=None,
        record_to=None,
        render=True,
        inspect_steps=(),
        image_shape=None,
        test_data=None,
        delay=0,
        completion_metrics=None,
        every=None,
        refresh_per_second=None,
        history_size=None,
        stream=None,
        config=None,
        source="auto",
        project_path=None,
        user_path=None,
        env=True,
        auto_init=None,
    ):
        if config is None:
            overrides = {"profile": profile}
            if every is not None:
                overrides["every"] = every
            if refresh_per_second is not None:
                overrides["refresh_per_second"] = refresh_per_second
            if history_size is not None:
                overrides["history_size"] = history_size
            config = MonitoringConfig.load(
                source=source,
                project_path=project_path,
                user_path=user_path,
                env=env,
                auto_init=auto_init,
                overrides=overrides,
            )
        elif profile is not None:
            raise TypeError("profile and config cannot be used together")
        if not isinstance(config, MonitoringConfig):
            raise TypeError("config must be a MonitoringConfig")

        steps = tuple(inspect_steps)
        if any(type(step) is not int or step < 1 for step in steps):
            raise ValueError("inspect_steps must contain positive integer step numbers")
        self.inspect_steps = frozenset(steps)
        if image_shape is not None and (len(image_shape) != 2 or any(type(n) is not int or not 1 <= n <= 128 for n in image_shape)):
            raise ValueError("image_shape must contain two dimensions between 1 and 128")
        self.image_shape = image_shape
        if not math.isfinite(delay) or delay < 0:
            raise ValueError("delay must be finite and nonnegative")
        if test_data is not None and (not isinstance(test_data, (list, tuple)) or len(test_data) != 2):
            raise ValueError("test_data must be a pair of inputs and targets")
        if test_data is not None and completion_metrics is not None:
            raise ValueError("Use either test_data or completion_metrics")
        self.test_data = test_data
        self.delay = delay
        if completion_metrics is not None and not callable(completion_metrics):
            raise TypeError("completion_metrics must be callable")
        self.completion_metrics = completion_metrics
        self.config = config
        self.needs_stage_timing = config.observations.stage_timing
        self.validation_every = config.observations.validation_every
        self.every = config.sampling.every
        self.refresh_per_second = config.refresh_per_second
        self.history_size = config.sampling.history_size
        self.stream = stream
        self.render = render
        self.losses = deque(maxlen=self.history_size)
        self.events = deque(maxlen=self.history_size)
        self._trend = MetricSeries(self.history_size)
        self._metric_series = {"loss": self._trend}
        self._presenter = MonitorPresenter()
        self._pipeline = ObservationPipeline(
            config.observations, config.diagnostics, record_to
        )
        self._renderer = None
        self._started_at: Optional[float] = None
        self._last_render_at = 0.0
        self._presentation_event = None
        self._run_step = 0
        self._run_epoch = 0
        self._base_epoch: Optional[int] = None
        self._total_steps = 0
        self._total_epochs = 0

    @classmethod
    def from_config(
        cls,
        *,
        source="auto",
        project_path=None,
        user_path=None,
        env=True,
        profile=None,
        focus=None,
        detail=None,
        scope=None,
        every=None,
        refresh_per_second=None,
        history_size=None,
        stream=None,
        auto_init=None,
        record_to=None,
        render=True,
        inspect_steps=(),
        image_shape=None,
        test_data=None,
        delay=0,
        completion_metrics=None,
    ) -> "LiveMonitor":
        """Create a monitor from resolved config and API overrides."""
        overrides = {}
        if profile is not None:
            overrides["profile"] = profile
        if focus is not None:
            overrides["focus"] = focus
        if detail is not None:
            overrides["detail"] = detail
        if scope is not None:
            overrides["scope"] = scope
        if every is not None:
            overrides["every"] = every
        if refresh_per_second is not None:
            overrides["refresh_per_second"] = refresh_per_second
        if history_size is not None:
            overrides["history_size"] = history_size

        config = MonitoringConfig.load(
            source=source,
            project_path=project_path,
            user_path=user_path,
            env=env,
            overrides=overrides,
            auto_init=auto_init,
        )
        return cls(config=config, stream=stream, record_to=record_to, render=render,
                   inspect_steps=inspect_steps, completion_metrics=completion_metrics, image_shape=image_shape,
                   test_data=test_data, delay=delay)

    def on_train_begin(self, ctx: TrainingContext):
        self._started_at = time.perf_counter()
        self._last_render_at = 0.0
        self._presentation_event = None
        self._run_step = 0
        self._run_epoch = 0
        self._base_epoch = ctx.epoch
        self._total_steps = max(0, int(ctx.total_steps or 0))
        self._total_epochs = max(0, int(ctx.total_epochs - ctx.epoch))
        self._last_validation = None
        self._last_epoch_metrics = None
        self._inspection = None
        self._skip_inspections = False
        self._preview_first = False
        self._panel = None
        self._view = ""
        self._smoothed_series = {}

        self.losses = deque(maxlen=self.history_size)
        self.events.clear()
        self._trend.reset()
        self._metric_series = {"loss": self._trend}
        metrics = getattr(ctx.model, "metrics", {})
        self._metric_names = {"loss", "lr", "val_loss", *metrics, *(f"val_{key}" for key in metrics)}
        directory = os.environ.get("VANILLANETS_PANEL")
        self._pipeline.activation_bins = self.config.observations.histogram_bins
        if self.render and directory and self.stream is None and os.path.isdir(directory):
            self._panel = EditorPanel(directory, ctx.model, self._pipeline)
            if not self._pipeline.activation_bins:
                self._pipeline.activation_bins = 16
        self._pipeline.start(ctx)

        if not self.render:
            return
        self._start_display(ctx)

    @_measure_monitor
    def _start_display(self, ctx):
        metrics = getattr(ctx.model, "metrics", {})
        rich = RichTerminalRenderer(self.stream)
        if self.stream is None and notebook_active():
            self._renderer = Dashboard(ctx.model)
            self._preview_first = True
        elif rich.start(ctx, self.config):
            self._renderer = rich
            self._preview_first = True
        else:
            fallback = FallbackRenderer(self.stream)
            fallback.start(ctx, self.config)
            self._renderer = fallback
            self._preview_first = getattr(fallback.stream, "isatty", lambda: False)()
        if self._panel:
            self._preview_first = True
            self._renderer.compact = True
        if self._panel or not isinstance(self._renderer, FallbackRenderer):
            if self.config.detail.loss_history and "loss" in self.config.focus.concepts:
                self._smoothed_series = {
                    name: MetricSeries(self.history_size, smoothing_window=20)
                    for name in ("loss", *metrics)
                }

    @_measure_monitor
    def on_epoch_begin(self, ctx: TrainingContext):
        self._sync_run_epoch(ctx)
        self._pipeline.epoch_begin()

    @_measure_monitor
    def on_forward_begin(self, ctx: TrainingContext):
        self._pipeline.forward_begin(ctx)

    @_measure_monitor
    def on_forward_end(self, ctx: TrainingContext):
        self._pipeline.forward(ctx)

    @_measure_monitor
    def on_loss_end(self, ctx: TrainingContext):
        self._pipeline.loss(ctx)

    @_measure_monitor
    def on_backward_end(self, ctx: TrainingContext):
        self._pipeline.backward(ctx)

    @_measure_monitor
    def on_update_begin(self, ctx: TrainingContext):
        self._pipeline.update_begin(ctx)
        if isinstance(self._renderer, RichTerminalRenderer) and not self._view:
            self._view = self._renderer.poll_view()
        selected = ctx.run_step in self.inspect_steps and not self._skip_inspections
        if self.render and (self._view or selected or (ctx.run_step == 1 and self._preview_first)):
            self._inspection = StepInspection(ctx)

    def on_update_end(self, ctx: TrainingContext):
        self._observe_update(ctx)
        if self.delay:
            start = time.perf_counter()
            try:
                time.sleep(self.delay)
            finally:
                ctx.delay_seconds += time.perf_counter() - start

    @_measure_monitor
    def _observe_update(self, ctx):
        self._run_step = ctx.run_step
        self._sync_run_epoch(ctx)

        self._pipeline.update(ctx)
        snapshot = self.latest_snapshot
        loss = snapshot.training_metrics.get("loss")
        if loss is not None:
            self.losses.append(loss)
        self._record_metrics(snapshot.training_metrics)
        if snapshot.learning_rate is not None:
            self._record_metrics({"lr": snapshot.learning_rate})
        if self._inspection is not None:
            self._show_inspection(ctx)

        if self._run_step not in (1, self._total_steps) and self._run_step % self.every:
            return

        event = MonitorEvent.from_context(ctx, "step")
        self.events.append(event.to_dict())
        self._render(event, force=False)

    @contextmanager
    def _pause(self):
        start = time.perf_counter()
        try:
            yield
        finally:
            duration = time.perf_counter() - start
            self._pipeline.paused_seconds += duration
            self._started_at += duration

    def _show_inspection(self, ctx):
        report = self._inspection.finish()
        self._inspection = None
        if self._panel:
            self._panel.inspect(report, ctx, self.image_shape)
        if isinstance(self._renderer, Dashboard):
            self._renderer.capture(report, ctx.batch, self.image_shape)
            return
        if self._panel and not self._view and report.step not in self.inspect_steps:
            return
        if isinstance(self._renderer, RichTerminalRenderer) and self._renderer.controls_active:
            if self._view or report.step in self.inspect_steps:
                self._presentation_event = MonitorEvent.from_context(ctx, "step")
                current = self._present(self._presentation_event)
                if self._panel:
                    self._panel.render(current, force=True, resume_key="Space")
                with self._pause():
                    action = self._renderer.navigate(report, current, self._view)
                self._view = " " if action is InspectionAction.NEXT else ""
                self._skip_inspections |= action is InspectionAction.SKIP_REMAINING
                if self._panel and not self._view:
                    self._renderer.render(current)
                    self._panel.render(current, force=True)
                return
        if report.step not in self.inspect_steps:
            self._renderer.show_inspection(report, pause=False)
            return
        waiting = getattr(self._renderer, "line_input", False)
        if waiting and self._panel:
            self._presentation_event = MonitorEvent.from_context(ctx, "step")
            current = self._present(self._presentation_event)
            self._panel.render(current, force=True, resume_key="Enter")
        if waiting:
            with self._pause():
                action = self._renderer.show_inspection(report)
        else:
            action = self._renderer.show_inspection(report)
        if waiting and self._panel:
            self._panel.render(current, force=True)
        self._skip_inspections = action is InspectionAction.SKIP_REMAINING

    @_measure_monitor
    def on_epoch_end(self, ctx: TrainingContext):
        self._sync_run_epoch(ctx)
        self._pipeline.epoch(ctx)
        if self._panel:
            self._panel.epoch(self._run_epoch, self.latest_snapshot)
        self._last_epoch_metrics = (self._run_epoch, self.latest_snapshot.training_metrics)
        validation = self.latest_snapshot.validation_metrics
        if validation:
            readings = {f"val_{name}": value for name, value in validation.items()}
            self._last_validation = (self._run_epoch, readings)
            self._record_metrics(readings)
        if self._renderer is None or not self.config.scope.epochs:
            return
        event = MonitorEvent.from_context(ctx, "epoch")
        is_final_epoch = (
            self._total_epochs > 0 and self._run_epoch >= self._total_epochs
        )
        if is_final_epoch and not isinstance(self._renderer, FallbackRenderer):
            self._presentation_event = event
            return
        self._render(event, force=is_final_epoch)

    def on_train_end(self, ctx: TrainingContext):
        extra_rows = {}
        try:
            self._pipeline.finish(ctx)
            if ctx.status == "completed" and self.test_data is not None:
                loss, metrics = ctx.model.evaluate(*self.test_data)
                extra_rows = {"Held-out test": {"loss": loss, **metrics}}
            if ctx.status == "completed" and self.completion_metrics is not None:
                extra_rows = self.completion_metrics(ctx.model)
        finally:
            renderer, self._renderer = self._renderer, None
            if renderer is not None:
                try:
                    renderer.stop()
                finally:
                    if self.summary is not None and ctx.status != "running":
                        presentation = (None if self._presentation_event is None
                                        else self._present(self._presentation_event))
                        summary = self._presenter.summary(self.summary, self.config, extra_rows)
                        renderer.finish(summary, presentation=presentation)
                        if self._panel:
                            self._panel.render(presentation, summary)

    def _record_metrics(self, values):
        for name, value in values.items():
            if name not in self._metric_names:
                continue
            series = self._metric_series.get(name)
            if series is None:
                series = self._metric_series[name] = MetricSeries(self.history_size)
            series.append(value, step=self._run_step)
            if name in self._smoothed_series:
                self._smoothed_series[name].append(value, step=self._run_step)

    @property
    def metric_history(self):
        """Bounded (run-relative step, value) pairs for training and validation metrics."""
        return {name: series.values() for name, series in self._metric_series.items()}

    @property
    def findings(self):
        """Retained distinct findings with occurrence counts and step evidence."""
        return self._pipeline.findings

    @property
    def summary(self):
        """Final status and observations once the current fit call has ended."""
        return self._pipeline.summary

    def snapshot_at(self, step, *, stage="update_end"):
        """Return a retained snapshot by global step, or None after eviction."""
        return next((snapshot for snapshot in reversed(self.snapshots)
                     if snapshot.global_step == step and snapshot.stage == stage), None)

    @property
    def latest_snapshot(self):
        """Return the latest structured training snapshot."""
        return self._pipeline.latest_snapshot

    @property
    def snapshots(self):
        """Return bounded structured training snapshots."""
        return self._pipeline.snapshots

    @property
    def latest_layers(self):
        """Return the latest sampled layer observations."""
        return self._pipeline.latest_layers

    def _sync_run_epoch(self, ctx: TrainingContext) -> None:
        epoch_int = int(ctx.epoch)
        if self._base_epoch is None:
            self._base_epoch = epoch_int - 1
        self._run_epoch = max(1, epoch_int - self._base_epoch)

    def _render(self, event: MonitorEvent, *, force: bool = False) -> None:
        if self._renderer is None:
            return
        if event.kind == "step" and not (self.config.scope.steps or self.config.scope.batches):
            return
        self._presentation_event = event
        now = time.perf_counter()
        interval = 1.0 / self.refresh_per_second
        if self._panel or isinstance(self._renderer, Dashboard):
            interval = max(interval, 0.25)
        if not force and now - self._last_render_at < interval:
            return
        presentation = self._present(event)
        if presentation is None:
            return
        self._last_render_at = now
        if self._panel and not self._panel.path.is_dir():
            self._panel = None
            self._renderer.compact = False
        self._renderer.render(presentation)
        if self._panel:
            self._panel.render(presentation, force=True)

    def _present(self, event):
        smoothed = {name: series.values() for name, series in self._smoothed_series.items()}
        history = {**self.metric_history, **smoothed} if smoothed or self.config.detail.level in ("detailed", "debug") else None
        return self._presenter.present(
            event,
            self.config,
            smoothed.get("loss") or self._trend.values(),
            started_at=self._started_at,
            run_epoch=self._run_epoch,
            run_step=self._run_step,
            total_steps=self._total_steps,
            total_epochs=self._total_epochs,
            snapshot=self.latest_snapshot,
            layers=self.latest_layers,
            findings=self.findings,
            last_validation=self._last_validation,
            last_epoch_metrics=self._last_epoch_metrics,
            metric_history=history,
            smoothed=bool(smoothed.get("loss")),
        )

    def _render_rich(self, event, ctx):
        """Compatibility helper for callers that inspect Rich output."""
        monitor_event = (
            event
            if isinstance(event, MonitorEvent)
            else MonitorEvent.from_dict(event, ctx)
        )
        presentation = self._presenter.present(
            monitor_event,
            self.config,
            self._trend.values(),
            started_at=self._started_at,
            run_epoch=self._run_epoch or monitor_event.epoch,
            run_step=self._run_step or monitor_event.step,
            total_steps=self._total_steps or ctx.total_steps,
        )
        renderer = self._renderer
        if not isinstance(renderer, RichTerminalRenderer):
            renderer = RichTerminalRenderer(self.stream)
        return renderer.render_panel(presentation)
