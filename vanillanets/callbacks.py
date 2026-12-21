"""Training callbacks, context, and history tracking."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TrainingContext:
    """Mutable state passed to callback hooks during ``Model.fit``."""

    model: Any
    epoch: int = 0
    step: int = 0
    batch: Optional[Tuple[Any, Any]] = None
    logs: Dict[str, Any] = field(default_factory=dict)
    stop_training: bool = False


class Callback:
    """Base class for training lifecycle callbacks.

    Set ``needs_validation = True`` on a subclass to request validation every
    epoch instead of only on print epochs.
    """

    needs_validation = False

    def on_train_begin(self, ctx: TrainingContext):
        pass

    def on_train_end(self, ctx: TrainingContext):
        pass

    def on_epoch_begin(self, ctx: TrainingContext):
        pass

    def on_epoch_end(self, ctx: TrainingContext):
        pass

    def on_forward_end(self, ctx: TrainingContext):
        pass

    def on_loss_end(self, ctx: TrainingContext):
        pass

    def on_backward_end(self, ctx: TrainingContext):
        pass

    def on_update_end(self, ctx: TrainingContext):
        pass


class History:
    """Epoch- and step-level training records returned by ``Model.fit``.

    All fields convert to JSON-serializable Python types via :meth:`to_dict`.
    """

    def __init__(self, metric_names: Optional[List[str]] = None, config: Optional[Dict[str, Any]] = None):
        names = list(metric_names or ())
        self.epochs: List[int] = []
        self.loss: List[float] = []
        self.metrics: Dict[str, List[float]] = {name: [] for name in names}
        self.lr: List[float] = []
        self.val_loss: List[Optional[float]] = []
        self.val_metrics: Dict[str, List[Optional[float]]] = {name: [] for name in names}

        self.steps: List[int] = []
        self.step_loss: List[float] = []
        self.step_metrics: Dict[str, List[float]] = {name: [] for name in names}
        self.step_lr: List[float] = []

        self.elapsed_seconds: float = 0.0
        self.config: Dict[str, Any] = dict(config or {})

    def record_step(self, step: int, loss: float, metrics: Dict[str, float], lr: float):
        self.steps.append(int(step))
        self.step_loss.append(float(loss))
        self.step_lr.append(float(lr))
        for name, value in metrics.items():
            self.step_metrics.setdefault(name, []).append(float(value))

    def record_epoch(
        self,
        epoch: int,
        loss: float,
        metrics: Dict[str, float],
        lr: float,
        val_loss: Optional[float] = None,
        val_metrics: Optional[Dict[str, float]] = None,
    ):
        self.epochs.append(int(epoch))
        self.loss.append(float(loss))
        self.lr.append(float(lr))
        for name, value in metrics.items():
            self.metrics.setdefault(name, []).append(float(value))

        self.val_loss.append(None if val_loss is None else float(val_loss))
        if val_metrics is None:
            for name in self.val_metrics:
                self.val_metrics[name].append(None)
        else:
            for name in self.val_metrics:
                val = val_metrics.get(name)
                self.val_metrics[name].append(None if val is None else float(val))

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable snapshot of the training history."""
        return {
            "epochs": list(self.epochs),
            "loss": list(self.loss),
            "metrics": {name: list(vals) for name, vals in self.metrics.items()},
            "lr": list(self.lr),
            "val_loss": list(self.val_loss),
            "val_metrics": {name: list(vals) for name, vals in self.val_metrics.items()},
            "steps": list(self.steps),
            "step_loss": list(self.step_loss),
            "step_metrics": {name: list(vals) for name, vals in self.step_metrics.items()},
            "step_lr": list(self.step_lr),
            "elapsed_seconds": float(self.elapsed_seconds),
            "config": dict(self.config),
        }


class _PrintCallback(Callback):
    """Default console logger used by ``Model.fit``.

    Printed training metrics are computed before the parameter update.
    """

    def __init__(self, print_every: int):
        self.print_every = print_every

    def on_epoch_end(self, ctx: TrainingContext):
        if not self.print_every or ctx.epoch % self.print_every:
            return

        logs = ctx.logs
        metric_names = ctx.model.metrics.keys()
        metric_str = ", ".join(
            f"{name}: {logs[name]:.3f}" for name in metric_names if name in logs
        )
        line = f"epoch: {ctx.epoch}"
        if metric_str:
            line += f", {metric_str}"
        line += f", loss: {logs['loss']:.3f}"
        line += f", lr: {logs['lr']:.6f}"

        if "val_loss" in logs and logs["val_loss"] is not None:
            val_metric_str = ", ".join(
                f"val_{name}: {logs[f'val_{name}']:.3f}"
                for name in metric_names
                if f"val_{name}" in logs and logs[f"val_{name}"] is not None
            )
            line += f", val_loss: {logs['val_loss']:.3f}"
            if val_metric_str:
                line += f", {val_metric_str}"

        print(line)
