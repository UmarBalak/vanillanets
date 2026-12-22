"""Configuration-aware presentation of normalized monitor events."""

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from .config import MonitoringConfig
from .events import MonitorEvent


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

    def line(self, *, sparkline: str = "") -> str:
        parts = []
        if self.show_epoch_progress:
            display_epoch = self.run_epoch if self.run_epoch is not None else self.epoch
            parts.append(f"epoch {display_epoch}/{self.total_epochs}")
        if self.show_batch_progress and self.batches > 1:
            parts.append(f"batch {self.batch}/{self.batches}")
        if self.show_step:
            parts.append(f"step {self.step}")
        if self.loss is not None:
            parts.append(f"loss={self._format_value(self.loss, 'loss')}")
        for name, value in self.metrics.items():
            parts.append(f"{name}={self._format_value(value, 'metric')}")
        for name, value in self.validation.items():
            parts.append(f"{name}={self._format_value(value, 'metric')}")
        if self.learning_rate is not None:
            parts.append(f"lr={self._format_value(self.learning_rate, 'lr')}")
        if self.eta is not None:
            parts.append(f"eta={self.eta:{self._precision('eta')}}s")
        if sparkline:
            parts.append(f"trend={sparkline}")
        if self.health:
            kinds = ", ".join(issue.get("kind", "issue") for issue in self.health)
            parts.append(f"health={kinds}")
        return "  ".join(parts)

    def _format_value(self, value: float, kind: str) -> str:
        if not math.isfinite(value):
            return str(value)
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
        if level != "minimal" and config.detail.health and "health" in concepts:
            health = list(event.health)

        loss_history: Tuple[float, ...] = ()
        if level != "minimal" and config.detail.loss_history and "loss" in concepts:
            loss_history = (
                losses
                if isinstance(losses, tuple)
                else tuple(float(value) for value in losses)
            )

        return MonitorPresentation(
            kind=event.kind,
            detail_level=level,
            epoch=event.epoch,
            batch=event.batch,
            batches=event.batches,
            step=event.step,
            total_epochs=event.total_epochs,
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
        )