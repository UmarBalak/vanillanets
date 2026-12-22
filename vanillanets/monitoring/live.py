"""LiveMonitor callback facade for configurable CLI monitoring."""

import math
import time
from collections import deque
from typing import List, Optional, Tuple

from vanillanets.callbacks import Callback, TrainingContext

from .config import MonitoringConfig
from .events import MonitorEvent
from .presenters import MonitorPresenter
from .renderers import FallbackRenderer, RichTerminalRenderer


class _LossSeries:
    """Fixed-capacity loss history preserving endpoints, spikes, troughs, and NaN/Inf."""

    def __init__(self, max_points: int):
        self.max_points = max(16, int(max_points))
        self._values: List[float] = []
        self._global_min: Optional[float] = None
        self._global_max: Optional[float] = None

    def reset(self) -> None:
        self._values.clear()
        self._global_min = None
        self._global_max = None

    def append(self, value: float) -> None:
        val = float(value)
        if math.isfinite(val):
            if self._global_min is None or val < self._global_min:
                self._global_min = val
            if self._global_max is None or val > self._global_max:
                self._global_max = val
        self._values.append(val)
        if len(self._values) >= self.max_points:
            self._compact()

    def values(self) -> Tuple[float, ...]:
        return tuple(self._values)

    def _compact(self) -> None:
        vals = self._values
        n = len(vals)
        if n <= 2:
            return
        compacted: List[float] = []
        pair_count = n // 2
        for p in range(pair_count):
            a = vals[2 * p]
            b = vals[2 * p + 1]
            if p == 0:
                compacted.append(a)
            elif p == pair_count - 1 and n % 2 == 0:
                compacted.append(b)
            elif math.isnan(a) or math.isnan(b):
                compacted.append(math.nan)
            elif not math.isfinite(a):
                compacted.append(a)
            elif not math.isfinite(b):
                compacted.append(b)
            elif self._global_max is not None and (
                a == self._global_max or b == self._global_max
            ):
                compacted.append(self._global_max)
            elif self._global_min is not None and (
                a == self._global_min or b == self._global_min
            ):
                compacted.append(self._global_min)
            else:
                compacted.append((a + b) * 0.5)
        if n % 2 == 1:
            compacted.append(vals[-1])
        self._values = compacted


class LiveMonitor(Callback):
    """Real-time CLI monitor with configurable scope and detail."""

    def __init__(
        self,
        *,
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
            overrides = {}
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
        if not isinstance(config, MonitoringConfig):
            raise TypeError("config must be a MonitoringConfig")

        self.config = config
        self.every = config.sampling.every
        self.refresh_per_second = config.refresh_per_second
        self.history_size = config.sampling.history_size
        self.stream = stream
        self.losses = deque(maxlen=self.history_size)
        self.events = deque(maxlen=self.history_size)
        self._trend = _LossSeries(max_points=max(self.history_size, 512))
        self._presenter = MonitorPresenter()
        self._renderer = None
        self._started_at: Optional[float] = None
        self._last_render_at = 0.0
        self._last_event: Optional[MonitorEvent] = None
        self._last_rendered_key = None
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
        return cls(config=config, stream=stream)

    def on_train_begin(self, ctx: TrainingContext):
        self._started_at = time.perf_counter()
        self._last_render_at = 0.0
        self._last_event = None
        self._last_rendered_key = None
        self._run_step = 0
        self._run_epoch = 0
        self._base_epoch = None
        self._total_steps = max(0, int(ctx.total_steps or 0))
        self._total_epochs = max(0, int(ctx.total_epochs or 0))

        self.losses = deque(maxlen=self.history_size)
        self.events.clear()
        self._trend.reset()

        rich = RichTerminalRenderer(self.stream)
        if rich.start(ctx, self.config):
            self._renderer = rich
        else:
            fallback = FallbackRenderer(self.stream)
            fallback.start(ctx, self.config)
            self._renderer = fallback

    def on_epoch_begin(self, ctx: TrainingContext):
        self._sync_run_epoch(ctx)

    def on_update_end(self, ctx: TrainingContext):
        self._run_step += 1
        self._sync_run_epoch(ctx)

        event = MonitorEvent.from_context(ctx, "step")
        if "loss" in event.logs:
            loss_value = float(event.logs["loss"])
            self.losses.append(loss_value)
            self._trend.append(loss_value)

        self._last_event = event

        if self._run_step % self.every:
            return

        self.events.append(event.to_dict())
        self._render(event, force=False)

    def on_epoch_end(self, ctx: TrainingContext):
        self._sync_run_epoch(ctx)
        event = MonitorEvent.from_context(ctx, "epoch")
        if self.config.scope.epochs:
            self._last_event = event
        is_final_epoch = (
            self._total_epochs > 0 and self._run_epoch >= self._total_epochs
        )
        self._render(event, force=is_final_epoch)

    def on_train_end(self, ctx: TrainingContext):
        if (
            self._last_event is not None
            and self._last_rendered_key != self._event_key(self._last_event)
        ):
            self._render(self._last_event, force=True)

        if self._renderer is not None:
            self._renderer.stop()
            self._renderer = None

    def _sync_run_epoch(self, ctx: TrainingContext) -> None:
        epoch_int = int(ctx.epoch)
        if self._base_epoch is None:
            self._base_epoch = epoch_int - 1
        self._run_epoch = max(1, epoch_int - self._base_epoch)

    def _event_key(self, event: MonitorEvent):
        return (event.kind, event.epoch, event.batch, event.step)

    def _render(self, event: MonitorEvent, *, force: bool = False) -> None:
        if self._renderer is None:
            return
        now = time.perf_counter()
        if not force and now - self._last_render_at < 1.0 / self.refresh_per_second:
            return
        presentation = self._presenter.present(
            event,
            self.config,
            self._trend.values(),
            started_at=self._started_at,
            run_epoch=self._run_epoch,
            run_step=self._run_step,
            total_steps=self._total_steps,
        )
        if presentation is None:
            return
        self._last_render_at = now
        self._last_rendered_key = self._event_key(event)
        self._renderer.render(presentation)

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
        if not isinstance(self._renderer, RichTerminalRenderer):
            raise RuntimeError("Rich renderer is not active")
        return self._renderer.render_panel(presentation)